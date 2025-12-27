import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

# ==========================================
# 1. ALGORITHM (Levenshtein Distance)
# ==========================================
def calculate_edit_distance(str1, str2):
    """
    Calculates Levenshtein distance using Dynamic Programming.
    Implementation matches the slide logic (no libraries).
    """
    n = len(str1)
    m = len(str2)
    
    # Initialize matrix of zeros
    dp = [[0 for _ in range(m + 1)] for _ in range(n + 1)]

    # Initialize boundaries
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    # Compute distances
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if str1[i - 1] == str2[j - 1]:
                cost = 0
            else:
                cost = 1 # Substitution cost
            
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # Deletion
                dp[i][j - 1] + 1,      # Insertion
                dp[i - 1][j - 1] + cost # Substitution
            )
            
    return dp[n][m]

def get_similarity_score(str1, str2):
    """Converts distance to percentage (0.0 to 1.0)"""
    if len(str1) == 0 and len(str2) == 0:
        return 1.0
    if len(str1) == 0 or len(str2) == 0:
        return 0.0
        
    dist = calculate_edit_distance(str1, str2)
    max_len = max(len(str1), len(str2))
    
    return 1.0 - (dist / max_len)

# ==========================================
# 2. DATASET (Words + Coordinates)
# ==========================================
# Coordinates (Long, Lat) extracted from your images [cite: 2142, 2144]
cities_data = {
    "Quetta": {
        "coords": (66.9749, 30.1798),
        "words": ["Pašto", "tsalor", "špaž", "tsənga", "muž", "zmā", "stā", "halək", "njiləi", "pša", "lmar", "tsok", "ḍēr zyāt", "ləž", "čšəl", "hagəi", "wo", "yəm", "dzəm", "žəba", "kor", "sta", "yiž", "plār"]
    },
    "Harnai": {
        "coords": (67.9374, 30.1044),
        "words": ["Pašto", "tsaler", "špož", "tsona", "moš", "mā eghē", "tāgha", "waṛīz", "čuwara", "ghədəi", "mērə", "čok", "tsaṭ", "ləž", "ghwətəl", "hoya", "wo", "ī", "drimī", "zbə", "kor", "sta", "yirz", "piyār"]
    },
    "Bannu": {
        "coords": (70.6454, 32.9909),
        "words": ["Pāštē", "sālēr", "špēž", "sərāng", "miž", "ēmo", "ēto", "wēṛkā", "wēṛkyē", "pšā", "myērə", "stərgā", "pirā zyot", "ləški", "čšəl", "yēya", "ēh", "yə", "sə", "žəbā", "kēr", "štā", "yiž", "plor"]
    },
    "Miranshah": {
        "coords": (70.1730, 32.9514),
        "words": ["Pāštē", "tsālwēr", "špēž", "tsərāng", "miž", "ēmo", "ēto", "wēṛkai", "ǰəlkiyē", "pšā", "ghormə", "stərgā", "rəṭ zyot", "ləški", "čšəl", "yēya", "ēh", "yə", "tsə", "žəbā", "kēr", "štā", "yiž", "plor"]
    },
    "Tanai Khost": {
        "coords": (69.8597, 33.3585),
        "words": ["Pāx̌tē", "tsālēr", "špēg", "tsərgē", "mig", "ēmo", "ēto", "wēṛkai", "ǰəlkiyē", "px̌ā", "myērə", "stərgā", "rəṭ zyot", "ləg", "tsəx̌əl", "yēya", "ēh", "yəm", "tsəm", "žəbā", "kēr", "štā", "yig", "plor"]
    },
    "Tirah": {
        "coords": (70.7517, 33.8094),
        "words": ["Pāxto", "tsālwor", "špēg", "tsərāng", "mu", "ēmo", "ēto", "wēṛkai", "wēṛkyē", "pxā", "myērə", "stərgā", "ḍēr zyot", "ləg", "tsəxəl", "woya", "ēh", "yəm", "tsəm", "ǰəba", "kolə", "štā", "yig", "plor"]
    },
    "Sherani": {
        "coords": (70.0803, 31.6167),
        "words": ["Paṣ̌to", "tsalor", "ʃpaz", "tsənga", "muz", "zmā", "stā", "halək", "nǰiləi", "pʃa", "lmar", "tsok", "ḍēr zyāt", "ləz", "čʃəl", "hagəi", "wo", "yəm", "dzəm", "zəba", "kor", "sta", "yiz", "plār"]
    },
    "Kandahar": {
        "coords": (65.7372, 31.6289),
        "words": ["Paṣ̌to", "tsalor", "špaẓ̌", "tsənga", "muẓ̌", "zmā", "stā", "halək", "nǰiləi", "pṣ̌a", "lmar", "tsok", "ḍēr zyāt", "ləẓ̌", "čṣ̌əl", "hagəi", "wo", "yəm", "dzəm", "žəba", "kor", "sta", "yiẓ̌", "plār"]
    },
    "Maidanshahr": {
        "coords": (68.8407, 34.3611),
        "words": ["Pax̌to", "tsalor", "špaγ̌", "tsənga", "muγ̌", "zmâ", "stâ", "halək", "ǰiləi", "px̌a", "lmar", "tsok", "ḍēr zyât", "ləγ̌", "tsəx̌əl", "hagəi", "wo", "yəm", "dzəm", "žəba", "kor", "sta", "yiγ̌", "plâr"]
    },
    "Kabul": {
        "coords": (69.2075, 34.5553),
        "words": ["Pəxto", "tsalor", "špag", "tsənga", "mung", "zəmā", "stā", "halək", "ǰinəi", "pxa", "nmar", "tsok", "ḍēr zyāt", "ləg", "tskəl", "hagəi", "wo", "yəm", "zəm", "žəba", "kor", "šta", "yig", "plār"]
    },
    "Peshawar": {
        "coords": (71.5249, 34.0151),
        "words": ["Puxto", "salor", "špag", "singa", "mung", "zamā", "stā", "halək", "ǰinē", "xpa", "nwar", "sok", "ḍēr zyāt", "ləg", "skəl", "hagē", "ao", "yəm", "zəm", "jəba", "kor", "šta", "yig", "plār"]
    },
    "Marwat": {
        "coords": (70.9012, 32.6135),
        "words": ["Paṣ̌to", "čālor", "špaž", "čərānga", "muž", "ēma", "ēta", "zərkayē", "ǰinkiyē", "pša", "lmar", "čok", "ḍēr zyāt", "ləẓ̌", "čšəl", "angəi", "aa", "yə", "ǰəm", "žəba", "kor", "sta", "iž", "plār"]
    }
}

city_names = list(cities_data.keys())
n_cities = len(city_names)
similarity_matrix = np.zeros((n_cities, n_cities))

# Calculate Similarity Matrix
for i in range(n_cities):
    for j in range(n_cities):
        if i == j:
            similarity_matrix[i][j] = 100.0
            continue
            
        city_a = city_names[i]
        city_b = city_names[j]
        words_a = cities_data[city_a]["words"]
        words_b = cities_data[city_b]["words"]
        
        total_score = 0
        count = min(len(words_a), len(words_b))
        
        for k in range(count):
            score = get_similarity_score(words_a[k], words_b[k])
            total_score += score
            
        avg_score = (total_score / count) * 100 
        similarity_matrix[i][j] = avg_score