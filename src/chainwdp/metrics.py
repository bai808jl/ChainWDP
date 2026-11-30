"""Classification metrics evaluated from raw model logits."""

import numpy as np
import torch
from torch.func import functional_call
from sklearn.metrics import f1_score, roc_auc_score, recall_score


@torch.no_grad()
def metrics(runner, wg, X, Y, classes):
    runner.model.eval()
    predictions = []
    loss = torch.zeros((), device=runner.device)
    for first in range(0, len(Y), 250):
        x = X[first : first + 250].to(runner.device)
        y = Y[first : first + 250].to(runner.device)
        logits = functional_call(runner.model, wg, (x,))
        loss += torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        predictions.append(logits.softmax(1))
    probs = torch.cat(predictions).cpu().numpy()
    truth = Y.cpu().numpy()
    pred = probs.argmax(1)
    auc = roc_auc_score(truth, probs, multi_class="ovr", average="macro", labels=np.arange(classes))
    return dict(
        accuracy=100 * float((pred == truth).mean()),
        macro_f1=100
        * f1_score(truth, pred, labels=np.arange(classes), average="macro", zero_division=0),
        macro_auc=float(auc),
        recall_per_class=recall_score(
            truth, pred, labels=np.arange(classes), average=None, zero_division=0
        ).tolist(),
        loss=float(loss.cpu()) / len(truth),
        records=len(truth),
    )
