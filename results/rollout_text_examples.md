# Rollout text examples (what the NCM head actually writes)

Checkpoint: runs/nib/best.pt
Episodes: 8 (earliest deaths + longest survivors)
Prediction decoded through the codec, side by side with the
codec-gold. first_error marks the first wrong code position.

## Episode 7  (n_codes 800, first_error 0, survival 0.0)

### GOLD (codec-decoded):
```

    def format_help_text(self, ctx: Context, formatter: HelpFormatter) -> None:
        """Writes the help text to the formatter if it exists."""
        if self.help is not None:
            # truncate the help text to the first form feed
            text = inspect.cleandoc(self.help).partition("\f")[0]
        else:
            text = ""

        if self.deprecated:
            text = _("(Deprecated) {text}").format(text=text)
```

### NCM HEAD WROTE (codec-decoded):
```
                                                                                                                                                                                                
```

## Episode 15  (n_codes 800, first_error 0, survival 0.0)

### GOLD (codec-decoded):
```


def _detect_program_name(
    path: t.Optional[str] = None, _main: t.Optional[ModuleType] = None
) -> str:
    """Type] = None
) -> str:
    """Determine the command used to run the program, for use in help
    text. If a file or entry point was executed, the file name is
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
```

### NCM HEAD WROTE (codec-decoded):
```
        #   
 the the the the the pytest # pytest.test        #   pytest  pytest   pytest # pytest test                                                                                                                                                
```

## Episode 26  (n_codes 800, first_error 0, survival 0.0)

### GOLD (codec-decoded):
```

            for param in other_cmd.params:
                if param.name not in kwargs and param.expose_value:
                    kwargs[param.name] = param.type_cast_value(  # type: ignore
                        ctx, param.get_default(ctx)
                    )

            # Track all kwargs as params, so that forward() will pass
            #
```

### NCM HEAD WROTE (codec-decoded):
```
                                                                                                                                                                                                
```

## Episode 33  (n_codes 800, first_error 0, survival 0.0)

### GOLD (codec-decoded):
```
                if os.path.islink(rv):
                    rv = os.readlink(rv)

                # Join dir_ with the resolved symlink if the resolved
                # path is relative. This will make it relative to the
                # original containing directory.
                if not os.path.isabs(rv):
                    rv = os.path.join(
```

### NCM HEAD WROTE (codec-decoded):
```
                                                                                                                                                                                                
```

## Episode 39  (n_codes 800, first_error 0, survival 0.0)

### GOLD (codec-decoded):
```
            self.type = types.convert_type(None, flag_value)

        self.is_flag: bool = is_flag
        self.is_bool_flag = is_flag and isinstance(self.type, types.BoolParamType)
        self.flag_value: tflag and isinstance(self.type, types.BoolParamType)
        self.flag_value: t.Any = flag_value

        # Counting
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
```

### NCM HEAD WROTE (codec-decoded):
```
                                                                                                                                                                                                
```

## Episode 64  (n_codes 800, first_error 0, survival 0.0)

### GOLD (codec-decoded):
```


def _is_jupyter_kernel_output(stream):
    while isinstance(stream, (_FixupStream, _NonClosingTextIOWrapper)):
    ter_kernel_output(stream):
    while isinstance(stream, (_FixupStream, _NonClosingTextIOWrapper)):
        stream = stream._stream

UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
```

### NCM HEAD WROTE (codec-decoded):
```
                                                                                                                                                                                                
```

## Episode 141  (n_codes 800, first_error 2, survival 0.0025)

### GOLD (codec-decoded):
```
import decimal
import io
import json as _json
import typing as tTiUN ChineseUNUN Michael Michael Michael Michael Michaelomon UN UNUNosition Mc MichaelUN Michael Mar690 MichaelUNUNUNUN AFUNKNOWNčUN West
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
```

### NCM HEAD WROTE (codec-decoded):
```
import os
import sys
from pathlib import Path
from typing import Dict
from typing import List
from typing typing Optional
 Optional
 Sound Front 308UN138UN690bladeTechSystemFabFabECKECKBirthINESSECK FIX
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN I Front Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN I Front Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN I Front Water  Daily
```

## Episode 123  (n_codes 800, first_error 1, survival 0.00125)

### GOLD (codec-decoded):
```
import click
from flask import current_app
from flask import g


def get_db(): Proto Bal 308 MichaelUN 265 MichaelUN Mar 308 MarSitUN UN 246UN690690UNUNččUNVision BEUNKNOWN
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN L Water  Daily
```

### NCM HEAD WROTE (codec-decoded):
```
import sys
from collections import defaultdict

from typing import Optional
from typing import Optional
from typing import Optionalfromfrom typing import Optional import pulDavid690UN690UN 308bladeECKSystemFabFabECKECKBirthINESSECK FIX
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN I Front Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN I Front Water  Daily
UNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUNUN I Front Water  Daily
```
