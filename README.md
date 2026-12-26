# MDD-Eval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25634951.svg)](https://doi.org/10.5281/zenodo.25634951)

### Installation

```bash
conda env create -f environment.yml
conda activate tf1-nv
```
### Resources
Checkpoints, library and tools: `mdd_models.zip` at https://doi.org/10.5281/zenodo.25646127<br />
Training and evaluation data (the `data` folder), not included in the Zenodo record: https://www.dropbox.com/s/r5eu8tvlmqclyko/resources.zip?dl=0<br />
unzip the files and put everything under the current folder

### Setup Tool
```
cd tools/best_checkpoint_copier
python setup install
```

### Train
```
bash train.sh
```

### Score the Evaluation Data
```
bash eval.sh
```

### Correlation Analysis
see the code in evaluation_notebook.ipynb

### Full Data

Full Machine-annotated Data: `mdd_data.zip` at https://doi.org/10.5281/zenodo.25646127 ([Dropbox mirror](https://www.dropbox.com/s/4bnha62u8uuj8ak/mdd_data.zip?dl=0))

Each split keeps the licence of its source dataset; see the README in the Zenodo record.

PLease cite the dataset paper if you use the respective split of MDD-Data: DailyDialog (Li et al., 2017), 
EmpatheticDialogues (Rashkin et al., 2019), TopicalChat (Gopalakrishnan et al., 2019), and ConvAI2 (Dinan et al., 2020)

### Cite the following if use code or resources in this repo

```
@inproceedings{zhang-etal-2021-mdd,
    title = "{MDD}-{E}val: Self-Training on Augmented Data for Multi-Domain Dialogue Evaluation",
    author = "Zhang, Chen  and
      D{'}Haro, Luis Fernando  and
      Friedrichs, Thomas  and
      Li, Haizhou",
    booktitle = "Proceedings of the 36th AAAI Conference on Artificial Intelligence",
    month = March,
    year = "2022",
    address = "Online",
    publisher = "Association for the Advancement of Artificial Intelligence",
}
```
