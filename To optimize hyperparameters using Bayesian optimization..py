python -m pip install numpy pandas scikit-learn scikit-optimize

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from skopt import BayesSearchCV
X,y = load_iris(return_X_y=True)
model = RandomForestClassifier(random_state=42)
opt = BayesSearchCV(model, {'n_estimators': (10,50)}, n_iter=5, cv=3)
opt.fit(X,y); print("Best Parameters:", opt.best_params_)