"""CPU commands do not import Torch, image models, or any GPU dependencies."""
import argparse
import json
from pathlib import Path

from .data import ROOT, verify_integrity


def main():
    parser = argparse.ArgumentParser(description='Final tabular RL image-count experiment')
    parser.add_argument('--root',type=Path,default=ROOT,help='Repository or compatible dataset root')
    commands = parser.add_subparsers(dest='command',required=True)
    check = commands.add_parser('verify',help='Verify all frozen metadata; optionally image pixels')
    check.add_argument('--images',action='store_true')
    replay = commands.add_parser('reproduce',help='Replay all saved policies and reproduce Human evaluation')
    replay.add_argument('--output',type=Path,default=Path('runs/reproduced'))
    training = commands.add_parser('train',help='Retrain Q-learning and SARSA on measured Train transitions')
    training.add_argument('--output',type=Path,default=Path('runs/retrained'))
    training.add_argument('--episodes',type=int,help='Defaults10000; other values are not the reported experiment')
    plot = commands.add_parser('plot',help='Plot recorded learning curves and measured comparisons')
    plot.add_argument('--output',type=Path,default=Path('runs/figures'))
    fetch = commands.add_parser('download-images',help='Download optional original PNGs from the GitHub release')
    collect = commands.add_parser('collect',help='Optional GPU recollection; dry-run unless --execute')
    collect.add_argument('--output',type=Path,default=Path('runs/new_collection'))
    collect.add_argument('--gpu',type=int,default=0)
    collect.add_argument('--execute',action='store_true')
    collect.add_argument('--download-models',action='store_true')
    args = parser.parse_args()
    if args.command=='verify':
        result = verify_integrity(args.root,images=args.images)
    elif args.command=='reproduce':
        from .experiment import reproduce
        result = reproduce(args.output,args.root)
    elif args.command=='train':
        from .experiment import retrain
        result = retrain(args.output,args.root,args.episodes)
    elif args.command=='plot':
        from .plots import plot_results
        result = plot_results(args.output,args.root)
    elif args.command=='download-images':
        from .download import download_images
        result = download_images(args.root)
    else:
        from .collection import collect_images
        result = collect_images(args.output,args.root,gpu=args.gpu,execute=args.execute,
                                download_models=args.download_models)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
