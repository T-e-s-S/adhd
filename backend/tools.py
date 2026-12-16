import psutil

def get_ram_usage():
    """Retrieve the computer's current RAM usage in GiB and percentage."""
    ram = psutil.virtual_memory()
    return {"total_ram" : round(ram.total / 1024 ** 3, 2), 
            "used_ram" : round(ram.used/ 1024 ** 3, 2),
            "usage_percentage" : ram.percent,
            "available_ram": round(ram.available / 1024 ** 3, 2)
            }


TOOLS = {get_ram_usage.__name__: get_ram_usage}
