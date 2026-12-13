"""Read the solver's numeric text outputs using bounded row storage."""

from math import isfinite

from ..domain import Output


class OutputFiles:
    @staticmethod
    def _files(workdir):
        for path in sorted(workdir.rglob("*")):
            relative = path.relative_to(workdir)
            if (
                any(part.startswith("__gui_") for part in relative.parts)
                or path.is_symlink()
                or not path.is_file()
            ):
                continue
            yield relative.as_posix(), path

    @staticmethod
    def _columns(stream):
        return len(stream.readline().split())

    def list(self, workdir):
        outputs = []
        for name, path in self._files(workdir):
            with path.open("rb") as stream:
                cols = self._columns(stream)
            outputs.append(Output(name, path.stat().st_size, cols))
        return outputs

    def read(self, workdir, name, cols, max_rows):
        for candidate, path in self._files(workdir):
            if candidate == name:
                with path.open("rb") as stream:
                    return self._read_rows(
                        stream, name, cols, max_rows, path.stat().st_size
                    )
        raise FileNotFoundError("Output not found")

    @staticmethod
    def _complete_rows(stream, size):
        remaining = size
        while remaining:
            line = stream.readline(remaining)
            if not line:
                break
            remaining -= len(line)
            if line.endswith(b"\n") and not line.isspace():
                yield line

    def _read_rows(self, stream, name, cols, max_rows, size):
        width = self._columns(stream)
        if cols is None:
            cols = list(range(width))
        if width and any(col >= width for col in cols):
            raise ValueError("Output column is out of range")
        # Bound JSON response size for wide recorders when all columns are selected.
        max_rows = min(max_rows, max(1, 1_000_000 // max(1, len(cols))))
        stream.seek(0)
        total = sum(1 for _ in self._complete_rows(stream, size))
        stride = max(1, (total + max_rows - 1) // max_rows)
        stream.seek(0)
        rows = []
        max_split = max(cols, default=-1) + 1
        for index, line in enumerate(self._complete_rows(stream, size)):
            if index % stride == 0:
                fields = line.split(None, max_split)
                try:
                    row = [float(fields[col]) for col in cols]
                except (IndexError, ValueError):
                    continue
                for col, value in zip(cols, row):
                    if not isfinite(value):
                        raise ValueError(
                            f"Output {name!r} has a non-finite value "
                            f"at row {index + 1}, column {col + 1}"
                        )
                rows.append(row)
        return {
            "name": name,
            "cols": cols,
            "rows": rows,
            "totalRows": total,
            "stride": stride,
        }
