import ast
def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False

    

def str2val(v):
    """Convert string from .cfg into correct Python type."""
    try:
        return ast.literal_eval(v)
    except Exception:
        return v