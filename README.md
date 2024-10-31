# DeconDTN-toolkit

The codebase structrue of this toolkit can be laid out similarly to [AIF 360](https://github.com/Trusted-AI/AIF360/tree/main) here. 

The skeleton of the repo can be:
```
├── algorithms
│   ├── dist_adjust
│   ├── hidden_state
│   ├── model_spec
│   └── statistical
├── data
└── evaluations

```
## Dataset
- HateSpeech (TBC)

## Algorithms
We aim to include the following debias algorithms in this toolkit:
### Statistical 
- Backdoor adjustment
### Distributional adjustment
- Oversampling
- Assorted data augmentation techniques
### Modify loss function / architecture
- Gradient reversal
- MMD
- GDRO
- ConGater
- ModDiffy
### Modify hidden states
- Confounder filtering
- Task vectors





