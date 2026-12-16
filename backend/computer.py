import os
import re
import stat
import subprocess

if __package__:
    from .permissions import DIRECTORY_FLAGS, DOCUMENT_TYPES, allowed_name, open_directory
else:
    from permissions import DIRECTORY_FLAGS, DOCUMENT_TYPES, allowed_name, open_directory


APPLICATIONS = {
    "calculator": "/usr/bin/gnome-calculator",
    "text_editor": "/usr/bin/gnome-text-editor",
}
MAX_FILE_BYTES = 8192
MAX_RESULTS = 40
MAX_ENTRIES = 5000
MAX_DEPTH = 12
SENSITIVE_TEXT = re.compile(
    r"-----BEGIN .*PRIVATE KEY|ssh-(rsa|ed25519)|"
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}|\b(?:gh[pousr]_|github_pat_|sk-|xox[baprs]-)\S{10,}|"
    r"bearer\s+\S+|://[^/\s]+:[^/\s]+@|"
    r"(?:password|passwd|passphrase|secret|token|api[_ -]?key|access[_ -]?key|"
    r"private[_ -]?key|authorization|cookie)[\w-]*[\"']?\s*[:=]",
    re.IGNORECASE,
)


def check_text(text):
    if "\x00" in text or SENSITIVE_TEXT.search(text):
        raise PermissionError("Binary or potentially sensitive content is restricted.")


def entries(directory, query=None):
    """List one directory or search descendants by literal filename."""
    results = []
    scanned = 0
    remaining = MAX_FILE_BYTES
    truncated = False

    def visit(fd, parent, depth):
        nonlocal scanned, remaining, truncated
        with os.scandir(fd) as children:
            for entry in children:
                scanned += 1
                if scanned > MAX_ENTRIES or len(results) >= MAX_RESULTS:
                    truncated = True
                    return
                if not allowed_name(entry.name):
                    continue
                path = parent / entry.name
                try:
                    info = entry.stat(follow_symlinks=False)
                    is_dir = stat.S_ISDIR(info.st_mode)
                    if is_dir and query is not None:
                        if depth >= MAX_DEPTH:
                            truncated = True
                            continue
                        child = os.open(entry.name, DIRECTORY_FLAGS, dir_fd=fd)
                        try:
                            visit(child, path, depth + 1)
                        finally:
                            os.close(child)
                        continue
                    if not is_dir:
                        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                                or path.suffix.lower() not in DOCUMENT_TYPES):
                            continue
                        if query is not None and query not in entry.name.casefold():
                            continue
                    remaining -= len(str(path).encode())
                    if remaining < 0:
                        truncated = True
                        return
                    results.append({"path": str(path), "type": "directory" if is_dir else "file"})
                except OSError:
                    # Inaccessible, removed or swapped entries are never followed.
                    continue

    with open_directory(directory) as fd:
        visit(fd, directory, 0)
    return {"untrusted_data": True, "entries": results, "truncated": truncated}


class ComputerTools:
    def __init__(self, permissions):
        self.permissions = permissions

    def search_files(self, query: str, path: str = "."):
        """Search permitted documents recursively by filename substring.

        Args:
            query: Literal part of the filename, case insensitive.
            path: Directory to search. Use . for the first allowed directory.
        """
        self.permissions.require("search_files")
        if not isinstance(query, str) or not query.strip() or len(query) > 128:
            raise ValueError("Provide a filename substring of 1 to 128 characters.")
        return entries(self.permissions.path(path), query.casefold())

    def list_directory(self, path: str = "."):
        """List permitted documents and folders in one directory.

        Args:
            path: Directory to list. Use . for the first allowed directory.
        """
        self.permissions.require("list_directory")
        return entries(self.permissions.path(path))

    def read_file(self, path: str):
        """Read a small UTF-8 document as untrusted data.

        Args:
            path: Filename relative to the first allowed directory or an allowed absolute path.
        """
        self.permissions.require("read_file")
        target = self.permissions.path(path, file=True)
        with open_directory(target.parent) as parent:
            info = os.stat(target.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PermissionError("Only regular documents with a single link can be read.")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(target.name, flags, dir_fd=parent)
            with os.fdopen(fd, "rb") as source:
                opened = os.fstat(fd)
                if not os.path.samestat(info, opened) or opened.st_nlink != 1:
                    raise PermissionError("File changed before opening.")
                data = source.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("File exceeds the 8192-byte limit.")
        text = data.decode("utf-8")
        check_text(text)
        return {"path": str(target), "untrusted_data": True, "content": text}

    def create_file(self, path: str, content: str):
        """Create a new UTF-8 document after user confirmation. Never overwrite a file.

        Args:
            path: New filename in an existing allowed directory.
            content: Exact text to save, at most 8192 UTF-8 bytes.
        """
        target = self.permissions.path(path, file=True)
        if target.suffix.lower() == ".py":
            raise PermissionError("Creating executable source files is restricted.")
        if not isinstance(content, str) or len(content.encode()) > MAX_FILE_BYTES:
            raise ValueError("Provide text of at most 8192 UTF-8 bytes.")
        check_text(content)
        with open_directory(target.parent) as parent:
            try:
                os.stat(target.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError("Destination already exists.")
            self.permissions.require("create_file", path=str(target), content=content)
            # The directory may have been moved or replaced during confirmation.
            with open_directory(target.parent) as current:
                if not os.path.samestat(os.fstat(parent), os.fstat(current)):
                    raise PermissionError("Directory changed during confirmation.")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            fd = os.open(target.name, flags, 0o600, dir_fd=parent)
            with os.fdopen(fd, "wb") as output:
                output.write(content.encode())
        return {"created": str(target)}

    def open_application(self, name: str):
        """Launch an approved application after user confirmation.

        Args:
            name: Either calculator or text_editor.
        """
        if not isinstance(name, str) or name not in APPLICATIONS:
            raise PermissionError("Application is restricted.")
        executable = APPLICATIONS[name]
        self.permissions.require("open_application", application=name, executable=executable)
        subprocess.Popen(
            [executable], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
        return {"launched": name}
