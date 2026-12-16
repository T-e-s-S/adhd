import os
import re
from contextlib import contextmanager
from enum import Enum
from pathlib import Path


class Permission(Enum):
    READ_ONLY = "read-only"
    APPROVAL_REQUIRED = "approval-required"
    RESTRICTED = "restricted"


PERMISSIONS = {
    "get_ram_usage": Permission.READ_ONLY,
    "get_cpu_usage": Permission.READ_ONLY,
    "get_gpu_usage": Permission.READ_ONLY,
    "get_battery_status": Permission.READ_ONLY,
    "get_disk_usage": Permission.READ_ONLY,
    "get_top_processes": Permission.READ_ONLY,
    "search_files": Permission.READ_ONLY,
    "list_directory": Permission.READ_ONLY,
    "read_file": Permission.READ_ONLY,
    "create_file": Permission.APPROVAL_REQUIRED,
    "open_application": Permission.APPROVAL_REQUIRED,
}

# Only allow document formats. Check every component, including configured roots.
DOCUMENT_TYPES = {".txt", ".md", ".rst", ".csv", ".tsv", ".json", ".py", ".log"}
SENSITIVE_NAME = re.compile(
    r"credential|secret|password|passwd|passphrase|token|private[._ -]?key|api[._ -]?key|"
    r"id_(rsa|dsa|ecdsa|ed25519)|authorized_keys|known_hosts|keyring|wallet|"
    r"(^|[._ -])(env|environment|ssh|aws|auth|keys?|cookies?|shadow|netrc|config|kube|"
    r"pem|p12|pfx|ppk|kdbx|gnupg|gpg|pgpass|npmrc|keystore)([._ -]|$)",
    re.IGNORECASE,
)
SYSTEM_DIRS = {"etc", "proc", "sys", "dev", "root", "boot", "run", "usr", "var"}
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def allowed_name(name):
    return (
        not name.startswith(".")
        and name.isprintable()
        and "\\" not in name
        and not SENSITIVE_NAME.search(name)
    )


@contextmanager
def open_directory(path):
    """Walk from / without following links, even if a component changes during the walk."""
    fd = os.open("/", DIRECTORY_FLAGS)
    try:
        for component in path.parts[1:]:
            child = os.open(component, DIRECTORY_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


class Permissions:
    def __init__(self, directories=(), confirm=None):
        self.confirm = confirm
        self.roots = []
        for directory in directories:
            root = Path(directory).expanduser().absolute()
            if (root.anchor != "/" or root in (Path("/"), Path.home()) or root.parts[1] in SYSTEM_DIRS
                    or not all(allowed_name(part) for part in root.parts[1:])):
                raise PermissionError("Choose a non-sensitive subdirectory for file access.")
            with open_directory(root):
                self.roots.append(root)

    def require(self, name, **details):
        permission = PERMISSIONS.get(name, Permission.RESTRICTED)
        if permission is Permission.RESTRICTED:
            raise PermissionError("Restricted tool.")
        if permission is Permission.APPROVAL_REQUIRED:
            if self.confirm is None or self.confirm(name, details) is not True:
                raise PermissionError("User approval required or declined.")

    def path(self, value, *, file=False):
        if not self.roots:
            raise PermissionError("File access disabled. Configure --allow-dir first.")
        if not isinstance(value, str) or not value or len(value) > 512:
            raise ValueError("Invalid path.")
        path = Path(value)
        if not path.is_absolute():
            path = self.roots[0] / path
        if (path.anchor != "/" or not any(path.is_relative_to(root) for root in self.roots)
                or not all(allowed_name(part) for part in path.parts[1:])):
            raise PermissionError("Restricted path.")
        if file and (path in self.roots or path.suffix.lower() not in DOCUMENT_TYPES):
            raise PermissionError("Restricted file type or path.")
        return path
