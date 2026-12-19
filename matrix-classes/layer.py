import numpy as np
import matlib


class Dense:
    """Fully connected layer:  a = activation(x @ W + b).

    Shapes: x is (batch, in_features), W is (in_features, out_features),
    b is (1, out_features), and z and a are (batch, out_features).
    """

    # name -> (activation, derivative evaluated at the pre-activation z, or None)
    _ACTIVATIONS = {
        "linear":  (None,           None),
        "relu":    (matlib.relu,    matlib.d_relu),
        "sigmoid": (matlib.sigmoid, matlib.d_sigmoid),
        "tanh":    (matlib.tanh,    matlib.d_tanh),
        "softmax": (lambda z: matlib.softmax(z, axis=1), None),
    }

    _LOSS_ALIASES = {
        "mse": "mse", "mean_squared_error": "mse",
        "mae": "mae", "mean_absolute_error": "mae",
        "huber": "huber",
        "bce": "bce", "binary_crossentropy": "bce",
        "cce": "cce", "categorical_crossentropy": "cce",
        "hinge": "hinge",
    }

    def __init__(self, in_features, out_features, activation="relu", distribution="normal"):
        if activation not in self._ACTIVATIONS:
            raise ValueError(
                f"unknown activation {activation!r}; choose from {sorted(self._ACTIVATIONS)}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.activation = activation
        self._act, self._d_act = self._ACTIVATIONS[activation]

        # He initialization suits ReLU; Xavier suits the others.
        shape = (self.in_features, self.out_features)
        if activation == "relu":
            self.W = matlib.he(shape, fan_in=self.in_features, distribution=distribution)
        else:
            self.W = matlib.xavier(shape, fan_in=self.in_features,
                                   fan_out=self.out_features, distribution=distribution)
        self.b = np.zeros((1, self.out_features), dtype=np.float32)

        # Saved by forward() for the backward pass.
        self.x = None   # inputs
        self.z = None   # pre-activation, x @ W + b (the derivatives need this)
        self.a = None   # output, activation(z)
        self.y_true = None
        self.loss_name = None
        self.loss_delta = 1.0

    def forward(self, x, training=True):
        """Compute the layer output. With training=True, keep what backprop will need."""
        x = np.array(x, dtype=np.float32)               # always a private copy
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"expected input of shape (batch, {self.in_features}), got {x.shape}")

        z = matlib.matmul(x, self.W)                    # x @ W
        matlib.add_bias(self.b, z, out=z)               # + b, added to every row
        a = z if self._act is None else self._act(z)

        if training:
            self.x, self.z, self.a = x, z, a
        return a

    def loss(self, y_true, loss="mse", delta=1.0):
        """Loss of the last forward pass, treating this layer as the output layer.

        Regression:     "mse", "mae", "huber" (delta is the quadratic-to-linear switch point)
        Classification: "bce"   binary cross-entropy; needs a sigmoid output
                        "cce"   categorical cross-entropy; needs a softmax output, and y_true
                                is one-hot (batch, classes) or integer labels (batch,)
                        "hinge" targets in {-1, +1} (or {0, 1}, converted)

        Reduction: mse, mae, huber, bce and hinge average over every element
        (batch * outputs). cce sums over classes and averages over the batch.
        Returns a Python float.
        """
        if self.a is None:
            raise RuntimeError("call forward(x, training=True) before loss()")
        name = self._LOSS_ALIASES.get(str(loss).lower())
        if name is None:
            raise ValueError(f"unknown loss {loss!r}; choose from {sorted(set(self._LOSS_ALIASES))}")

        y = self._prepare_targets(y_true, name)
        a = self.a.astype(np.float64)       # float64 for the reductions; the layer stays float32

        if name == "mse":
            d = a - y
            value = np.mean(d * d)

        elif name == "mae":
            value = np.mean(np.abs(a - y))

        elif name == "huber":
            ad = np.abs(a - y)
            quad = np.minimum(ad, delta)
            value = np.mean(0.5 * quad * quad + delta * (ad - quad))

        elif name == "bce":
            if self.activation != "sigmoid":
                raise ValueError("bce needs a sigmoid output layer")
            if y.min() < 0 or y.max() > 1:
                raise ValueError("bce targets must be in [0, 1]")
            z = self.z.astype(np.float64)   # from the logits: stable for large |z|
            value = np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))

        elif name == "cce":
            if self.activation != "softmax":
                raise ValueError("cce needs a softmax output layer")
            z = self.z.astype(np.float64)   # log-softmax from the logits: no log(0)
            shifted = z - z.max(axis=1, keepdims=True)
            log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            value = np.mean(-(y * log_p).sum(axis=1))

        else:  # hinge
            value = np.mean(np.maximum(0.0, 1.0 - y * a))

        self.y_true, self.loss_name, self.loss_delta = y, name, delta   # kept for the backward pass
        return float(value)

    def _prepare_targets(self, y_true, name):
        """Return float64 targets with the same shape as the layer output."""
        y = np.asarray(y_true)
        batch, out = self.a.shape

        if name == "cce" and (y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1 and out > 1)):
            labels = y.reshape(-1)          # integer class labels -> one-hot
            if labels.shape[0] != batch or not np.all(labels == np.round(labels)):
                raise ValueError("cce labels must be integers, one per sample")
            labels = labels.astype(np.int64)
            if labels.min() < 0 or labels.max() >= out:
                raise ValueError(f"cce labels must be in [0, {out - 1}]")
            y = np.eye(out)[labels]
        else:
            y = y.astype(np.float64)
            if y.ndim == 1 and out == 1:
                y = y.reshape(-1, 1)

        if y.shape != self.a.shape:
            raise ValueError(f"targets have shape {y.shape}, expected {self.a.shape}")

        if name == "hinge":
            values = set(np.unique(y).tolist())
            if values <= {0.0, 1.0}:
                y = 2.0 * y - 1.0
            elif not values <= {-1.0, 1.0}:
                raise ValueError("hinge targets must be in {-1, +1} or {0, 1}")
        return y

    def output_delta(self, y_true=None, loss=None, delta=None):
        """dL/dz: the loss gradient with respect to each node's weighted input z = x @ W + b.

        Returns a float32 array of shape (batch, out_features). Row i holds one value per
        node for sample i, so a single sample gives a (1, out_features) row vector.
        It uses the targets and loss saved by the last loss() call. Alternatively pass
        y_true and loss (and delta for huber) to compute them here.
        The scaling matches loss(): 1/(batch*outputs) for mse, mae, huber, bce and hinge,
        and 1/batch for cce.
        """
        if self.a is None:
            raise RuntimeError("call forward(x, training=True) first")
        if y_true is not None:
            if loss is None:
                raise ValueError("pass loss= together with y_true")
            self.loss(y_true, loss, 1.0 if delta is None else delta)   # validates and saves
        elif self.y_true is None:
            raise RuntimeError("call loss() first, or pass y_true and loss")

        name, y = self.loss_name, self.y_true
        d = self.loss_delta if delta is None else delta
        a = self.a.astype(np.float64)
        n, k = a.shape

        if name == "cce":                           # softmax + cross-entropy: derivative folded in
            dz = (a - y) / n
        elif name == "bce":                         # sigmoid + cross-entropy: derivative folded in
            dz = (a - y) / (n * k)
        else:
            # dL/da for the elementwise losses
            if name == "mse":
                da = 2.0 * (a - y) / (n * k)
            elif name == "mae":
                da = np.sign(a - y) / (n * k)
            elif name == "huber":
                da = np.clip(a - y, -d, d) / (n * k)
            else:                                   # hinge (subgradient, 0 where y*a >= 1)
                da = np.where(y * a < 1.0, -y, 0.0) / (n * k)

            # chain rule through the activation: dL/dz = dL/da * da/dz
            if self.activation == "softmax":        # full Jacobian: each a_j depends on every z
                dz = a * (da - (da * a).sum(axis=1, keepdims=True))
            elif self._d_act is None:               # linear
                dz = da
            else:                                   # relu, sigmoid, tanh
                dz = matlib.multiply(da.astype(np.float32), self._d_act(self.z))

        return np.asarray(dz, dtype=np.float32)

    def hidden_delta(self, next_layer, next_delta):
        """dL/dz for this (hidden) layer, given the layer after it.

        next_layer: the Dense layer that consumed this layer's output.
        next_delta: that layer's dL/dz, shape (batch, next_layer.out_features). It comes
                    from output_delta() if next_layer is the output layer, otherwise from
                    its own hidden_delta().

        Returns a float32 array of shape (batch, out_features): one value per node per sample.

            dL/da = next_delta @ next_layer.W.T      (each node's effect through the next layer)
            dL/dz = dL/da * activation'(z)           (chain rule through this layer's activation)
        """
        if self.z is None:
            raise RuntimeError("call forward(x, training=True) first")
        if next_layer.in_features != self.out_features:
            raise ValueError(
                f"next layer expects {next_layer.in_features} inputs, "
                f"this layer produces {self.out_features}")
        next_delta = np.asarray(next_delta, dtype=np.float32)
        expected = (self.z.shape[0], next_layer.out_features)
        if next_delta.shape != expected:
            raise ValueError(f"next_delta has shape {next_delta.shape}, expected {expected}")

        da = matlib.matmul(next_delta, next_layer.W, trans_b=True)    # (batch, out_features)

        if self.activation == "softmax":            # full Jacobian: each a_j depends on every z
            a = self.a.astype(np.float64)
            da64 = da.astype(np.float64)
            dz = a * (da64 - (da64 * a).sum(axis=1, keepdims=True))
        elif self._d_act is None:                   # linear
            dz = da
        else:                                       # relu, sigmoid, tanh
            dz = matlib.multiply(da, self._d_act(self.z))
        return np.asarray(dz, dtype=np.float32)

    def gradients(self, delta):
        """dL/dW and dL/db from this layer's delta (dL/dz).

        delta: shape (batch, out_features), from output_delta() or hidden_delta().
        Returns (dW, db) as float32 arrays with the same shapes as W (in, out) and b (1, out),
        and also saves them as self.dW and self.db for the optimizer step.

            dW = x.T @ delta       z = x @ W + b, so each weight sees its input times its node's delta
            db = sum of delta over the batch
        """
        if self.x is None:
            raise RuntimeError("call forward(x, training=True) first")
        delta = np.asarray(delta, dtype=np.float32)
        expected = (self.x.shape[0], self.out_features)
        if delta.shape != expected:
            raise ValueError(f"delta has shape {delta.shape}, expected {expected}")

        self.dW = matlib.matmul(self.x, delta, trans_a=True)         # (in_features, out_features)
        self.db = matlib.sum(delta, axis=0).reshape(1, -1)           # (1, out_features)
        return self.dW, self.db

    __call__ = forward