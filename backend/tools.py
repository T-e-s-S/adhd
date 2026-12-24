import csv
import subprocess
import time

import psutil

if __package__:
    from .computer import ComputerTools
    from .permissions import PERMISSIONS, Permission, Permissions
else:
    from computer import ComputerTools
    from permissions import PERMISSIONS, Permission, Permissions


SAMPLE_SECONDS = 0.25


def get_ram_usage():
    """Retrieve the computer's current RAM usage in GiB and percentage."""
    ram = psutil.virtual_memory()
    return {"total_ram" : round(ram.total / 1024 ** 3, 2), 
            "used_ram" : round(ram.used/ 1024 ** 3, 2),
            "usage_percentage" : ram.percent,
            "available_ram": round(ram.available / 1024 ** 3, 2)
            }


def get_cpu_usage():
    """Measure overall CPU utilization across all logical CPUs as a percentage."""
    return {"cpu_usage_percent": psutil.cpu_percent(interval=SAMPLE_SECONDS)}


def _gpu_number(value):
    # Unsupported sensors can return N/A even when the other fields are valid.
    if value in {"N/A", "[N/A]", "[Not Supported]", "[Unknown Error]", ""}:
        return None
    return int(value)


def get_gpu_usage():
    """Read NVIDIA GPU utilization (%), VRAM (MiB) and temperature (Celsius) per GPU."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=5
        ).stdout
    except FileNotFoundError:
        return {"error": "nvidia-smi is unavailable."}
    except subprocess.TimeoutExpired:
        return {"error": "nvidia-smi timed out."}
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        return {"error": "nvidia-smi could not read the NVIDIA GPU or driver."}

    if not output.strip() or output.strip() == "No devices were found":
        return {"error": "No NVIDIA GPUs detected."}

    gpus = []
    try:
        for row in csv.reader(output.strip().splitlines(), skipinitialspace=True):
            index, name, usage, used, total, temperature = row
            gpus.append({
                "index": int(index),
                "name": name,
                "gpu_usage_percent": _gpu_number(usage),
                "vram_used_mib": _gpu_number(used),
                "vram_total_mib": _gpu_number(total),
                "temperature_celsius": _gpu_number(temperature),
            })
    except (csv.Error, ValueError):
        return {"error": "Unexpected nvidia-smi output."}
    return {"gpus": gpus}


def get_battery_status():
    """Read battery charge (%), external power connection and remaining time in seconds."""
    battery = psutil.sensors_battery()
    if battery is None:
        return {"error": "No battery reading available."}
    return {
        "charge_percent": round(battery.percent, 1),
        "power_plugged": battery.power_plugged,
        "remaining_seconds": battery.secsleft if battery.secsleft >= 0 else None,
    }


def get_disk_usage():
    """Read total, used and free storage (GiB) and utilization (%) on the root filesystem."""
    disk = psutil.disk_usage("/")
    return {
        "path": "/",
        "total_gib": round(disk.total / 1024**3, 2),
        "used_gib": round(disk.used / 1024**3, 2),
        "free_gib": round(disk.free / 1024**3, 2),
        "usage_percent": disk.percent,
    }


def get_top_processes():
    """List the five busiest processes by CPU (100% per core), with PID and resident RAM (MiB)."""
    # Start all CPU measurements together so we only wait once.
    processes = []
    for process in psutil.process_iter():
        try:
            process.cpu_percent()
            processes.append(process)
        except psutil.Error:
            continue

    time.sleep(SAMPLE_SECONDS)
    readings = []
    for process in processes:
        try:
            readings.append({
                "pid": process.pid,
                "cpu_percent": process.cpu_percent(),
                "name": process.name(),
                "ram_rss_mib": round(process.memory_info().rss / 1024**2, 2),
            })
        except psutil.Error:
            # A process may have exited or become inaccessible while sampling.
            continue

    if not readings:
        return {"error": "No readable processes."}
    readings.sort(key=lambda row: (row["cpu_percent"], row["ram_rss_mib"]), reverse=True)
    return {"top_by_cpu": readings[:5]}


def build_monitoring_tools():
    functions = (
        get_ram_usage, get_cpu_usage, get_gpu_usage, get_battery_status,
        get_disk_usage, get_top_processes,
    )
    return {
        function.__name__: function for function in functions
        if PERMISSIONS.get(function.__name__) is Permission.READ_ONLY
    }


def build_tools(directories=(), confirm=None):
    permissions = Permissions(directories, confirm)
    computer = ComputerTools(permissions)
    functions = (
        computer.search_files, computer.list_directory, computer.read_file,
        computer.create_file, computer.open_application,
    )
    return build_monitoring_tools() | {
        function.__name__: function for function in functions
        if PERMISSIONS.get(function.__name__, Permission.RESTRICTED) is not Permission.RESTRICTED
    }


TOOLS = build_tools()
