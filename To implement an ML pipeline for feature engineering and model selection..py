python -m pip install pandas numpy scikit-learn

from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
X,y = load_iris(return_X_y=True)
model = make_pipeline(StandardScaler(), DecisionTreeClassifier())
model.fit(X,y); print(model.predict(X[:5]))