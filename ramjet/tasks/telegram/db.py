from ramjet.settings import prd
from ramjet.settings.mongo import create_mongo_client


def get_db():
    mongo = create_mongo_client(prd, admin=True)
    return mongo["telegram"]
