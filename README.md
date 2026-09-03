# CLTTattention
- Alejandro Rodriguez-Garcia, a.rodriguez-garcia2@ncl.ac.uk
- Anindya Ghosh, anindya.ghosh@ncl.ac.uk
- Giulia D'Angelo, giulia.dangelo@fel.cvut.cz
- Arthur Aubret, aubret@fias.uni-frankfurt.de

## Dataset
- foveations_dataset (local)
- [rotations_dataset_h5](https://www.dropbox.com/scl/fo/mthcxstg0ekm42fzvzjmk/AEnNdbptksy9wdRyDh8D_v8?rlkey=ui35ozzy7qlrdr46mrr1nokfu&st=2vg0oxkm&dl=0)

## Project Overview
This repository models a robot that uses visual attention and contrastive learning through time to discriminate between objects. The robot performs saccadic eye movements, rapidly shifting its gaze across objects, while learning to differentiate them based on features observed over time.

### Key Concepts

- **Saccades**: The robot mimics biological eye movements to focus on different parts of an object, via proto-object attentional mechanisms.
- **Contrastive Learning Through Time**: The system learns by comparing different views of the same object at different time steps, improving its ability to distinguish between similar objects.


```
train_loss          supervised online classifier training loss
train_acc           supervised online classifier training accuracy

ssl_loss            SimCLR loss
action_loss         action-conditioned future-latent prediction InfoNCE loss
action_acc          training future-latent top-1 retrieval accuracy


test_acc                       held-out classification accuracy
test_sameobj_retrieval_acc     held-out same-object future-latent top-1 retrieval accuracy
```

### References

- [Event driven bio-inspired attentive system for the iCub humanoid robot on SpiNNaker](https://iopscience.iop.org/article/10.1088/2634-4386/ac6b50/meta)
- [Self-supervised visual learning from interactions
with objects](https://arxiv.org/pdf/2407.06704)

## Running the code

You can run the code with the following command:

`python train.py --config-name ACT_simclrtt_fov --config-path config/fov`

Run logs are available [here](https://wandb.ai/alejandrorodriguezgarcia00/EvFovCLTT?nw=nwuseralejandrorodriguezgarcia00)






