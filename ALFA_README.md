## alfa Dataset
- X: Shape `(4529, 25, 35)` - 4529 samples, 25 time steps and 35 features
- y: Shape `(4529,)` - Labels 


### Train
```bash
python train.py --c config/alfa/fixmatch_alfa_400_0.yaml
```

```bash
python train.py --c config/alfa/fixmatch_alfa_bilstm_400_0.yaml
```


## Evaluation

```bash
python eval.py --dataset alfa --num_classes 7 --net lstm_classifier --load_path saved_models/alfa/fixmatch_alfa_400_0/latest_model.pth


```
Semi-supervised-learning/
├── ALFA/                                  

├── config/alfa/                            
│   ├── fixmatch_alfa_40_0.yaml
│   ├── fixmatch_alfa_400_0.yaml
├── semilearn/
│   ├── datasets/
│   │   └── ts_datasets/                
│   │       ├── datasetbase.py
│   │       └── alfa.py
│   └── nets/
│       └── lstm/                         
│           └── lstm_classifier.py
├── prepare_alfa_data.py                 
└── train.py                               
```
