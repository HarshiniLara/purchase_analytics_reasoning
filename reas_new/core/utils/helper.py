"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   17/05/24

"""
import tracemalloc


def get_memory_usage():
    _, peak = tracemalloc.get_traced_memory()
    return round(peak / 1024, 3)
