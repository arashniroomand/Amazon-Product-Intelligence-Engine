import os

# Get the directory where this config file is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Go up one level to the project root
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

CATEGORY_CSV_PATH = os.path.join(PROJECT_ROOT, 'Data', 'amazon_categories.csv')
CATEGORY_EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, 'Data', 'category_embeddings.npy')
CATEGORY_IDS_PATH = os.path.join(PROJECT_ROOT, 'Data', 'category_ids.npy')
CATEGORY_NAMES_PATH = os.path.join(PROJECT_ROOT, 'Data', 'category_names.npy')

