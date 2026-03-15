import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

X = [1, 2, 3]

Wf = 0.5
Uf = 0.1
bf = 0

Wi = 0.6
Ui = 0.2
bi = 0

Wc = 0.7
Uc = 0.3
bc = 0

Wo = 0.8
Uo = 0.4
bo = 0

# initial states
h = 0
C = 0

for x in X:
    
    # forget gate
    f = sigmoid(Wf*x + Uf*h + bf)
    
    # input gate
    i = sigmoid(Wi*x + Ui*h + bi)
    
    # candidate cell
    C_tilde = tanh(Wc*x + Uc*h + bc)
    
    # cell state update
    C = f*C + i*C_tilde
    
    # output gate
    o = sigmoid(Wo*x + Uo*h + bo)
    
    # hidden state
    h = o * tanh(C)
    
    print("Input:", x)
    print("f =", f, "i =", i, "C~ =", C_tilde)
    print("C =", C, "h =", h)
    print("--------------")

# prediction layer
Wy = 4
by = 0

y_pred = Wy * h + by

print("Predicted next value =", y_pred)
