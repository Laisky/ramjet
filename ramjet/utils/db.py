from aiographql.client import GraphQLClient

from ramjet import settings
from ramjet.settings.mongo import create_mongo_client


# only support twitter
def get_db():
    return create_mongo_client(settings)


# deprecated: use get_db instead
get_conn = get_db


def get_gq_cli():
    return GraphQLClient(endpoint="https://gq.laisky.com/query/")
