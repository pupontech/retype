import sys

from .ui import fast_ui_entry

_fast = fast_ui_entry(sys.argv[1:])
if _fast is not None:
    raise SystemExit(_fast)

from .cli import main  # noqa: E402

raise SystemExit(main())
