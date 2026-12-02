"""Gate complementary personal decoders on Wang development and audit each subject."""
import numpy as np


def standard(s):
    return (s-s.mean(-1,keepdims=True))/np.maximum(s.std(-1,keepdims=True),1e-7)
