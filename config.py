from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "stats_times_regular_final.csv"

TEAMS = {
    "1610612741": {
        "name": "Chicago Bulls",
        "short": "CHI",
        "color": "#bc3545",
    },
    "1610612750": {
        "name": "Minnesota Timberwolves",
        "short": "MIN",
        "color": "#137b69",
    },
}

VARIABLES = (
    "pontos",
    "rebotes",
    "assistencias",
    "roubos_bola",
    "tocos",
    "faltas_pessoais",
    "cestas_tres_convertidas",
)

IQR_FACTOR = 1.5
ZSCORE_LIMIT = 3.0
GRUBBS_ALPHA = 0.05
CONTAMINATION = 0.05
KNN_NEIGHBORS = 5
DBSCAN_EPS = 0.5
DBSCAN_MIN_SAMPLES = 5
LOF_NEIGHBORS = 20

CLUSTER_K_VALUES = (2, 3, 4)
CLUSTER_RANDOM_STATE = 42
KMEANS_INIT = "k-means++"
KMEANS_N_INIT = 10
GMM_N_INIT = 5
CLUSTER_DBSCAN_EPS = 1.85
CLUSTER_DBSCAN_EPS_VALUES = (1.60, 1.85, 2.20)
CLUSTER_DBSCAN_MIN_SAMPLES = 3
CLUSTER_COLORS = (
    "#1c705c",
    "#d97724",
    "#3b6fb6",
    "#bc3545",
    "#7b4ea3",
    "#5c6b73",
)
