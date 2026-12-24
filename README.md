# Traffic sign study

Open Traffic_Sign_Enhanced.pdf to read the paper. Full_Confusion_Matrix.pdf provides an enlarged view of the 43 classes.

## Editing the paper

Use Traffic_Sign_Enhanced.tex as the main file in a LaTeX project. Keep the graphics and table files alongside it. Use a TeX Live installation with elsarticle, lmodern, booktabs, graphicx, url, geometry and hyperref. Compile twice with pdfLaTeX to resolve references. The figures and tables are ready to use.

## CS877 release d3-final

Ahtisham Ul Hassan Malik · 624383

The manuscript plan is Manuscript_Plan_624383.pdf. The commands below use Python 3.12 and run in the repository root. They regenerate all tables and figures from saved results on CPU. No retraining or downloads of model weights are required.

```sh
python -m pip install -r requirements.txt
python rebuild.py
pdflatex Traffic_Sign_Enhanced.tex
pdflatex Traffic_Sign_Enhanced.tex
pdflatex Manuscript_Plan_624383.tex
```

## Commands for each result

The single command runs analyse.py followed by visuals.py and the split audit. Run it once for all rows. It replaces the generated files. See analysis.txt and verification.txt for checks.

| Report item | Command | Output and evidence |
|---|---|---|
| Split audit | python rebuild.py | audit.tex from ConvNeSe-T and pooling split files |
| Table 1 | python rebuild.py | t1.tex from data/result2.json, two prediction archives and values transcribed from the sources in data/literature.csv |
| Table 2 | python rebuild.py | t2.tex and Full_Confusion_Matrix.pdf from data/full/test_predictions.csv, verified against all 1,849 cells of the uploaded confusion matrix |
| Table 3 | python rebuild.py | t3.tex from per-image predictions in both ZIPs |
| Table 4 | python rebuild.py | t4.tex from FlipON histories and predictions |
| Table 5 | python rebuild.py | t5.tex and confusion.csv from the three FlipON predictions, rows 33, 34, 36, 37, 38, 39 |
| Table 6 | python rebuild.py | t6.tex from spatial predictions and history |
| Table 7 | python rebuild.py | t7.tex from paired spatial predictions |
| Table 8 | python rebuild.py | t8.tex from class recall across both ZIPs |
| Table 9 | python rebuild.py | t9.tex from true and predicted opposite pairs in both ZIPs |
| Figure 1 | python rebuild.py | architecture.pdf from model definitions and photo 00081 |
| Figure 2 | python rebuild.py | pooling_map.pdf from the three pooling designs, their reported scores and an illustrative grid |
| Figure 3 | python rebuild.py | full_curves.pdf from the 70-epoch training history |
| Figure 4 | python rebuild.py | training.pdf from the three ten-epoch histories |
| Figure 5 | python rebuild.py | pooling.pdf from the pooling history |
| Figure 6 | python rebuild.py | examples.pdf from five photos and matched predictions |
| Figure 7 | python rebuild.py | reversals.pdf from six directional classes and three seeds |
| Figure 8 | python rebuild.py | classes.pdf from class recall across seeds |
| Supplement | python rebuild.py | Full_Confusion_Matrix.pdf from the long run |

## Raw results

- data/full/ and data/result2.json contain the 70-epoch predictions, history, metrics, split and summary.
- data/FlipON_10ep_results.zip contains the shorter runs for seeds 42, 43 and 44.
- data/CS877_Spatial_Results_068e1e77ec9ed7d8.zip contains the pooling experiment. Leave both archives compressed.
- data/literature.csv records the published comparisons used in Table 1. These are transcribed reference scores. The diagram layout and labels in visuals.py describe the experiment as run.
- gt.csv contains the official test labels. photos/ contains the five illustrated examples. notebooks/ includes the training code, which requires the GTSRB data and local path settings if used separately.
- paired_intervals.csv gives the paired differences and intervals for Table 7. The same images were evaluated across three seeds.

## Sources

The paper gives the references for the model diagrams and data. The five photos in photos/ and the labels in gt.csv come from the German Traffic Sign Recognition Benchmark by Stallkamp and colleagues. The images show real examples from the official test set.

- https://benchmark.ini.rub.de/gtsrb_dataset.html
- https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip
- https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip
- Original ConvNeSe paper by Wei and colleagues https://doi.org/10.1016/j.heliyon.2024.e26182
