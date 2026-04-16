from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

def train_model(X, y):

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=20)
    X_pca = pca.fit_transform(X_scaled)

    X_train, X_test, y_train, y_test = train_test_split(
        X_pca, y, test_size=0.2, random_state=42
    )

    model = SVC(kernel='rbf', probability=True)
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)

    joblib.dump(model, "saved/model.pkl")
    joblib.dump(pca, "saved/pca.pkl")
    joblib.dump(scaler, "saved/scaler.pkl")

    return f"Model trained successfully. Accuracy: {acc:.2f}"