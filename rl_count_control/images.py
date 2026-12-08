"""Frozen image tools used by the final experiment; lazy GPU imports only."""
from pathlib import Path
import json


def action_prompt(action,category,predicted,additions):
    singular,plural = (('red apple','red apples') if category=='apple' else
                      ('blue ceramic cup','blue ceramic cups'))
    if action=='remove':
        return f'Remove the rightmost {singular}. Keep everything else unchanged.'
    if action!='add' or type(predicted) is not int or predicted<0:
        raise ValueError('Invalid edit action/current count')
    side = 'left' if additions%2==0 else 'right'
    location = f'in the empty lower-{side} foreground, separate from all existing objects'
    return (f'Add exactly one new {singular} {location}. The final image should contain exactly {predicted+1} {plural}. '
        f'Match the existing {plural} in size, material, color, shape, lighting and shadow. '
        'Keep every existing object unchanged in its original position, size and appearance. '
        'Preserve the background and all other objects. Do not add text or any other objects.')


def count_prompt(category):
    target = 'red apples' if category=='apple' else 'blue ceramic cup bodies'
    return (f'Count the actual visible {target} in this image. Count each distinct body once; '
        'handles are not separate objects. Ignore objects of other kinds. '
        'Return only a JSON object with one key, "count", whose value is a nonnegative integer. '
        'If the objects cannot be counted, return {"count":null}. No explanation.')


def parse_count(raw):
    text = raw.strip()
    if text.startswith('```json\n') and text.endswith('\n```'):
        text = text[8:-4]
    elif text.startswith('```\n') and text.endswith('\n```'):
        text = text[4:-4]
    value = json.loads(text)
    if not isinstance(value,dict) or set(value)!={'count'}:
        raise ValueError('Expected exactly one JSON count key')
    count = value['count']
    if count is not None and (type(count) is not int or count<0):
        raise ValueError('Count must be a nonnegative integer or null')
    return count


def prepare_image_inputs(tokenizer,processor,image,text):
    messages = [dict(role='user',content=[dict(type='image'),dict(type='text',text=text)])]
    rendered = tokenizer.apply_chat_template(messages,tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    pixels = processor(images=image,return_tensors='pt')
    n = int(pixels['image_grid_thw'][0].prod())//processor.merge_size**2
    if rendered.count('<|image_pad|>')!=1:
        raise ValueError('Expected one still image placeholder')
    rendered = rendered.replace('<|image_pad|>','<|image_pad|>'*n)
    tokens = tokenizer(rendered,return_tensors='pt',return_token_type_ids=False)
    image_token = tokenizer.convert_tokens_to_ids('<|image_pad|>')
    if int((tokens['input_ids']==image_token).sum())!=n:
        raise ValueError('Image token/patch count mismatch')
    tokens['mm_token_type_ids'] = (tokens['input_ids']==image_token).long()
    return dict(tokens)|dict(pixels)


class FrozenModels:
    def __init__(self,config,gpu=0,download=False):
        import torch
        from diffusers import Flux2KleinPipeline
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        if not torch.cuda.is_available() or gpu not in range(torch.cuda.device_count()):
            raise RuntimeError('Requested logical CUDA device is unavailable')
        if torch.cuda.mem_get_info(gpu)[0]<30*2**30:
            raise RuntimeError('Need30 GiB free VRAM before loading; no other jobs are stopped')
        self.torch,self.gpu,self.config = torch,gpu,config
        torch.set_num_threads(8)
        paths = {name:Path(snapshot_download(**dict(repo_id=config[name]['model_id'],
            revision=config[name]['revision'],local_files_only=not download))) for name in ['editor','counter']}
        self.editor = Flux2KleinPipeline.from_pretrained(str(paths['editor']),
            torch_dtype=torch.bfloat16,local_files_only=True)
        if not self.editor.config.is_distilled:
            raise ValueError('Expected the frozen distilled4B model')
        self.editor.enable_model_cpu_offload(gpu_id=gpu)
        self.editor.set_progress_bar_config(disable=True)
        path = paths['counter']
        self.tokenizer = AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        self.tokenizer.chat_template = (path/'chat_template.jinja').read_text()
        self.processor = Qwen2VLImageProcessorPil.from_pretrained(str(path),local_files_only=True,
            size={'shortest_edge':65536,'longest_edge':1048576})
        self.counter = Qwen3_5ForConditionalGeneration.from_pretrained(str(path),local_files_only=True,
            trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa',
            device_map={'':f'cuda:{gpu}'}).eval()

    def generate(self,prompt,seed,destination,image=None):
        from PIL import Image
        torch,gpu = self.torch,self.gpu
        if torch.cuda.mem_get_info(gpu)[0]<12*2**30:
            raise RuntimeError('Need12 GiB free before a generation/edit call')
        inputs = dict(self.config['image_settings'],prompt=prompt,
            generator=torch.Generator(device=f'cuda:{gpu}').manual_seed(seed))
        if image is not None:
            inputs['image'] = Image.open(image).convert('RGB')
        with torch.inference_mode():
            result = self.editor(**inputs).images[0].convert('RGB')
        destination = Path(destination)
        destination.parent.mkdir(parents=True,exist_ok=True)
        result.save(destination)
        return dict(seed=seed,prompt=prompt,editor_revision=self.config['editor']['revision'])

    def count(self,image,category):
        from PIL import Image
        torch,gpu = self.torch,self.gpu
        if torch.cuda.mem_get_info(gpu)[0]<4*2**30:
            raise RuntimeError('Need4 GiB free before a count call')
        inputs = prepare_image_inputs(self.tokenizer,self.processor,
            Image.open(image).convert('RGB'),count_prompt(category))
        inputs = {k:v.to(f'cuda:{gpu}') for k,v in inputs.items()}
        inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16)
        with torch.inference_mode():
            tokens = self.counter.generate(**inputs,do_sample=False,max_new_tokens=128)
        raw = self.tokenizer.decode(tokens[0,inputs['input_ids'].shape[-1]:],skip_special_tokens=True)
        try:
            count,error = parse_count(raw),None
        except (ValueError,TypeError) as exc:
            count,error = None,str(exc)
        return dict(predicted_count=count,parse_error=error,raw_response=raw,
                    counter_prompt=count_prompt(category),counter_revision=self.config['counter']['revision'])
