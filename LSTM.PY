

import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def add(a, b):
    return [x + y for x, y in zip(a, b)]

def scalar_mul(s, v):
    return [s * x for x in v]

def hadamard(a, b):
    return [x * y for x, y in zip(a, b)]

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def tanh(x):
    return math.tanh(x)

def vec_sigmoid(v):
    return [sigmoid(x) for x in v]

def vec_tanh(v):
    return [tanh(x) for x in v]



class Linear:
    def __init__(self, in_dim, out_dim):
        self.W = [
            [random.uniform(-0.1, 0.1) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.b = [0.0] * out_dim

    def forward(self, x):
        return [dot(w, x) + b for w, b in zip(self.W, self.b)]


class LSTMCell:
    def __init__(self, input_dim, hidden_dim):
        self.hidden_dim = hidden_dim
        total_dim = input_dim + hidden_dim

        self.Wf = Linear(total_dim, hidden_dim)  # forget
        self.Wi = Linear(total_dim, hidden_dim)  # input
        self.Wg = Linear(total_dim, hidden_dim)  # candidate
        self.Wo = Linear(total_dim, hidden_dim)  # output

    def forward(self, x, h_prev, c_prev):
        concat = x + h_prev

        f = vec_sigmoid(self.Wf.forward(concat))
        i = vec_sigmoid(self.Wi.forward(concat))
        g = vec_tanh(self.Wg.forward(concat))
        o = vec_sigmoid(self.Wo.forward(concat))

        c = add(hadamard(f, c_prev), hadamard(i, g))
        h = hadamard(o, vec_tanh(c))

        return h, c



class LSTM:
    def __init__(self, input_dim, hidden_dim):
        self.cell = LSTMCell(input_dim, hidden_dim)
        self.hidden_dim = hidden_dim

    def forward(self, sequence):
        h = [0] * self.hidden_dim
        c = [0] * self.hidden_dim

        outputs = []
        for x in sequence:
            h, c = self.cell.forward(x, h, c)
            outputs.append(h)

        return outputs


if __name__ == "__main__":
    input_dim = 3
    hidden_dim = 5

    lstm = LSTM(input_dim, hidden_dim)

    # toy sequence (seq_len = 4)
    sequence = [
        [1.0, 0.0, 0.5],
        [0.3, 0.2, 0.1],
        [0.0, 1.0, 0.2],
        [0.9, 0.1, 0.0]
    ]

    outputs = lstm.forward(sequence)

    print("Output shape:", len(outputs), "x", len(outputs[0]))
    print("Last hidden state:", outputs[-1])
