\# LSTM From Scratch (Pure Python)



A \*\*from-scratch implementation of a Long Short-Term Memory (LSTM) network using only pure Python\*\*.



No NumPy.  

No PyTorch.  

No TensorFlow.



This project is built \*\*for learning and clarity\*\*, not performance.



---



\## 📌 Overview



LSTMs are usually treated as black boxes inside deep learning libraries.  

This repository breaks that abstraction and shows \*\*how an LSTM actually works internally\*\*.



You will see:

\- How gates are computed

\- How long-term and short-term memory are updated

\- Why element-wise (Hadamard) gating is essential

\- How information flows across time steps



---



\## 🧠 What You Will Learn



\- Vector operations (dot product, Hadamard product)

\- Sigmoid and tanh activations

\- Linear (fully-connected) layers

\- LSTM gates:

&nbsp; - Forget gate

&nbsp; - Input gate

&nbsp; - Candidate memory

&nbsp; - Output gate

\- Difference between:

&nbsp; - Long-term memory (`c`)

&nbsp; - Short-term memory (`h`)

\- How sequences are processed step-by-step



---



\## 📂 Project Structure



.

├── lstm.py # Complete LSTM implementation (pure Python)

├── README.md # Project documentation





---



\## ⚙️ How the LSTM Works (High Level)



At each time step `t`:



1\. Concatenate input `x\_t` and previous hidden state `h\_{t-1}`

2\. Compute four gates:

&nbsp;  - Forget gate (`f`)

&nbsp;  - Input gate (`i`)

&nbsp;  - Candidate memory (`g`)

&nbsp;  - Output gate (`o`)

3\. Update cell state:

c\_t = f ⊙ c\_{t-1} + i ⊙ g



4\. Compute hidden state:

h\_t = o ⊙ tanh(c\_t)





The \*\*Hadamard (element-wise) product\*\* allows each memory cell to be gated independently.



---



\## 🚀 Running the Code



\### Requirements

\- Python 3.x



\### Run

```bash

python lstm.py

Example Output

Output shape: 4 x 5

Last hidden state: \[0.03, -0.02, 0.01, ...]

🧪 Example Input

sequence = \[

&nbsp;   \[1.0, 0.0, 0.5],

&nbsp;   \[0.3, 0.2, 0.1],

&nbsp;   \[0.0, 1.0, 0.2],

&nbsp;   \[0.9, 0.1, 0.0]

]

Sequence length: 4



Input dimension: 3



Hidden dimension: 5

MLP     : 71.4%
LSTM    : 84.9%


