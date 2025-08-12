# SmolVLA

![img.png](img.png)
Key issue is generalization
- across datatypes, envs, tasks. 
- Additionally, the high heterogeneity of robot morphologies, sensors, actuation modes,
control frequencies, and data formats results in "data islands"

Key change happening:
- Swap the self- attention with a mix of 
1. 2 x cross attention and
2. 1 x Self-attention

These cater to 3 inputs: 
1. language instruction
2. RGB images
3. Robot state (joint and encoder)

Terminology to be understood: flow matching

SmolVLA

Training datasets: publically available datasets - Hugging face perhaps- validity of dataset?
Evaluation on low cost robots- SO101 Le robot


Arcitectural advanatages:

1. skipping layers in VLM
2. minimal usage of visual tokens
3. using pretrained VLM
4. interleaving of cross attn + self attn

In a typical synchronous inference setup, observation processing (e.g., analyzing sensor data or inputs), 
action prediction (e.g., deciding the next move), and action execution (e.g., performing the action) occur sequentially, 
causing delays as each step waits for the previous one to complete. 

Asynchronous inference setup:
collects observations independent of the action
Uses nn or reinforcement learning, thereby breaking the sequential processing
Immediate execution without waiting for obs updates, new predictions

VLM: Vision language model : Pretrained Vision encoder + pretrained LLM
Datasets: Labelled image caption datasets, next fine tuning with instruction- tuning datasets. a subset of 481 community datasets

Sizes: 
OpenVLA (7 Billion params)
Decoder only transformer (DoT): 14M parameters (2M without visual backbone), only around 2-3M parameters are trainable, comparing to 33-270M+ in the SOTA models 
SmolVLA: 450 Million Params, 100 million Params for the action expert
Pi_O  3.3 Billion params- VLA --> VLM + flow matching
ACT: 80 million params: CVAE (conditional variational autoencoder)

Model:
1. Pretrained VLM tuned for perception - converted to features : SmolVLM-2 used.
   Images are transformed into token using an efficient encoder- using a token shuffling technique.
   Language tokens are tokenized too
   Sensorimotor states/values are tokenized too.

    Concatenation of Visual + Language + Sensorimotor tokens

2. finetuned action expert- produces actions - based on the above features. 


No layer skipping as it has no added advantages. SmolVLM has L layers in total.
Out of which N/2 are eliminated for speed without compromising inference quality. 
What does skipping computation in the VLM mean?

Use features from the first N < L layers out of available L layers. 
Before training, discard top layers L-N.

Caching, 
Using focus or representative section of the entire image
Reusing previous image frames if the next and current frames are not too different

![img_1.png](img_1.png)

where v_theta is the action expert which predicts the action chunk: 
A_t = (at, at+1, at+2...at+n)
V_theta = conditional flow matching transformer

The action expert is trained to predict a vector field $ \mathbf{u}(\mathbf{A}_t^T | \mathbf{A}_t) $, 
which represents the direction and magnitude of change needed to transform noisy actions $ \mathbf{A}_t^T $ into the target actions $ \mathbf{A}_t $.

This measures the mean squared error between the predicted vector field and the true vector field, guiding the model to refine noisy actions.

Noisy actions $ \mathbf{A}_t^T $ are created by adding controlled noise (via $ \tau $ and $ \epsilon $) to the target actions $ \mathbf{A}_t $.
The model iteratively refines these noisy actions over multiple steps (e.g., 10 steps in inference) to produce smooth, continuous action sequences suitable for high-frequency control (up to 50Hz).

There are multiple Interleaved cross and causal self-attention layers.
What is the advantage of this architecture? 

Steps: 200K
Batch_size : 256

![img_2.png](img_2.png)

Optimizer_ adam = Beta1: 0.9 and beta2:0.95
Action_expert chunk size: 50 actions


Ablation study

Architecture of the model
