# Fall2026_RL_Final_Project

![사과개수딱맞조 — 처음 만든 사과1·사과2 캐릭터](assets/team-banner.png)

<p align="center">
  <code>12026***6 박*연</code>&nbsp;&nbsp;
  <code>12026***7 이*석</code>
</p>

그림을 그리는 모델은 그대로 두고 하나를 추가할지, 삭제할지, 멈출지를 Q-learning과 SARSA로 학습해서 규칙, 무작위 방법과 비교했습니다.

[![보고서 PDF 보기](assets/buttons/report-pdf.svg)](reports/rl_count_control_v044.pdf)
[![PPT 다운로드](assets/buttons/report-ppt.svg)](reports/rl_count_control_v044.pptx)
[![상세 실행·재현 안내](assets/buttons/reproduction.svg)](docs/reproduction.md)

## 🌱 실행 방법

Python 3.11 이상이면 됩니다. 아래 명령은 GPU나 추가 패키지 없이, **저장된 실제 편집 기록으로 결과를 재현**합니다. 이미지를 새로 생성하지는 않습니다.

```bash
git clone https://github.com/Lucypothesis/Fall2026_RL_Final_Project.git
cd Fall2026_RL_Final_Project

python -m rl_count_control verify
python -m rl_count_control reproduce --output runs/reproduced
python -m unittest discover -s tests -v
```

Q-learning과 SARSA를 다시 학습하려면 다음 명령을 실행하면 됩니다. 출력 폴더가 이미 있다면 다른 이름을 사용하세요.

```bash
python -m rl_count_control train --output runs/retrained
```

## 📦 학습 결과 다운로드

이미지 모델은 새로 학습하지 않았고, 학습한 Q-table 60개를 공개했습니다.

[![학습된 Q-table 전체 ZIP 다운로드](assets/buttons/q-tables.svg)](https://github.com/Lucypothesis/Fall2026_RL_Final_Project/releases/download/v1.0.0/trained_q_tables.zip)
[![실제 실험 이미지 다운로드](assets/buttons/experiment-images.svg)](https://github.com/Lucypothesis/Fall2026_RL_Final_Project/releases/download/v1.0.0/final_image_cache.tar.gz)

## 📖 보고서

아래는 위 PDF의 전체 22쪽입니다. 각 이미지를 누르면 크게 볼 수 있습니다.

[![보고서 1쪽](reports/pages/page-01.jpg)](reports/pages/page-01.jpg)

[![보고서 2쪽](reports/pages/page-02.jpg)](reports/pages/page-02.jpg)

[![보고서 3쪽](reports/pages/page-03.jpg)](reports/pages/page-03.jpg)

[![보고서 4쪽](reports/pages/page-04.jpg)](reports/pages/page-04.jpg)

[![보고서 5쪽](reports/pages/page-05.jpg)](reports/pages/page-05.jpg)

[![보고서 6쪽](reports/pages/page-06.jpg)](reports/pages/page-06.jpg)

[![보고서 7쪽](reports/pages/page-07.jpg)](reports/pages/page-07.jpg)

[![보고서 8쪽](reports/pages/page-08.jpg)](reports/pages/page-08.jpg)

[![보고서 9쪽](reports/pages/page-09.jpg)](reports/pages/page-09.jpg)

[![보고서 10쪽](reports/pages/page-10.jpg)](reports/pages/page-10.jpg)

[![보고서 11쪽](reports/pages/page-11.jpg)](reports/pages/page-11.jpg)

[![보고서 12쪽](reports/pages/page-12.jpg)](reports/pages/page-12.jpg)

[![보고서 13쪽](reports/pages/page-13-numbering-fixed.jpg)](reports/pages/page-13-numbering-fixed.jpg)

[![보고서 14쪽](reports/pages/page-14.jpg)](reports/pages/page-14.jpg)

[![보고서 15쪽](reports/pages/page-15.jpg)](reports/pages/page-15.jpg)

[![보고서 16쪽](reports/pages/page-16.jpg)](reports/pages/page-16.jpg)

[![보고서 17쪽](reports/pages/page-17.jpg)](reports/pages/page-17.jpg)

[![보고서 18쪽](reports/pages/page-18.jpg)](reports/pages/page-18.jpg)

[![보고서 19쪽](reports/pages/page-19.jpg)](reports/pages/page-19.jpg)

[![보고서 20쪽](reports/pages/page-20.jpg)](reports/pages/page-20.jpg)

[![보고서 21쪽](reports/pages/page-21.jpg)](reports/pages/page-21.jpg)

[![보고서 22쪽](reports/pages/page-22.jpg)](reports/pages/page-22.jpg)
