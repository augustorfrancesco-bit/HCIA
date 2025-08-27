# project2/al_state.py

import pandas as pd
from sklearn.model_selection import train_test_split

# Global datasets (in-memory simulation)
DL = pd.DataFrame(columns=["review", "sentiment"])  # Labeled
DU = pd.DataFrame()                                 # Unlabeled
X_test, y_test = None, None                         # Test set
