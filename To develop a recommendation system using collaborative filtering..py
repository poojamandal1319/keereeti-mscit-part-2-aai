python -m pip install pandas scikit-learn

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
data = [[5,4,0],[4,5,0],[0,4,5]]
df = pd.DataFrame(data)
sim = cosine_similarity(df)
print(sim.round(2))