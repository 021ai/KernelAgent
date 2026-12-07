# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Render the results and artifact locations for a generation session."""

import os
import traceback
from pathlib import Path
from typing import Any


def _summary(result: dict[str, Any], elapsed: float, directory: str, name: str) -> str:
    heading = "Generation Summary" if result["success"] else "Generation Failed"
    header = f"## {heading}\n\n**⏱️ Time:** {elapsed:.2f} seconds\n"
    if result["success"]:
        details = f"""**🏆 Winner:** Worker {result["worker_id"]}
**🔄 Rounds:** {result["rounds"]} refinement rounds
**📁 Session:** `{name}`

## Performance Metrics

- **Successful Worker:** {result["worker_id"]}
- **Refinement Iterations:** {result["rounds"]}
- **Total Generation Time:** {elapsed:.2f}s
- **Average Time per Round:** {elapsed / max(result["rounds"], 1):.2f}s

## Next Steps

1. Review the generated kernel code above
2. Test the kernel with your specific use case
3. Download files for further development
4. Modify parameters and re-generate if needed
"""
    else:
        details = f"""**❌ Error:** {result["message"]}
**📁 Session:** `{name}`

## Troubleshooting

1. **Check Problem Description:** Ensure it's clear and specific
2. **Review Test Code:** If provided, make sure it's valid Python
3. **Check Environment:** Verify OpenAI API key and model access
4. **Try Simpler Problem:** Start with basic operations

## Debug Information

- Session Directory: `{directory}`
- Check agent logs in the session directory for detailed error information
"""
    return header + details


def _session_information(directory: str, name: str) -> str:
    timestamp = name.rpartition("_")[2] if "_" in name else "Unknown"
    return f"""## Session Information

**📁 Session Directory:** `{name}`
**🕐 Timestamp:** {timestamp}
**📂 Full Path:** `{directory}`

## Generated Files

The following files were created in the session directory:

- `problem.txt` - Original problem description
- `test.py` - Generated or provided test code
- `seed_*.py` - Initial kernel variations
- `final_kernel.py` - Final successful kernel (if any)
- `result.json` - Complete generation results
- `workers/` - Individual worker logs and attempts

## Accessing Files

You can find all generated files in:
```
{directory}
```
"""


def _download_information(directory: str) -> str:
    return f"""## 📥 Download Generated Files

### Main Files
- **Kernel Code:** `{directory}/final_kernel.py`
- **Test Code:** `{directory}/test.py`
- **Results:** `{directory}/result.json`

### All Files Location
```bash
# Copy all generated files
cp -r {directory} ./my_kernel_session/
```

### Quick Start
```python
# Use the generated kernel
from my_kernel_session.final_kernel import *

# Run the test
cd my_kernel_session && python test.py
```
"""


def generation_fields(
    result: dict[str, Any], elapsed: float,
) -> tuple[str, str, str, str, str, str]:
    directory = result["session_dir"]
    name = os.path.basename(directory)
    if result["success"]:
        status = f"✅ **SUCCESS!** Generated kernel in {elapsed:.2f}s"
        kernel = result["kernel_code"]
        try:
            tests = (Path(directory) / "test.py").read_text()
        except OSError:
            tests = "Test code not available"
        downloads = _download_information(directory)
    else:
        status = f"❌ **FAILED** after {elapsed:.2f}s: {result['message']}"
        kernel = tests = downloads = ""

    return (
        status, kernel, tests, _summary(result, elapsed, directory, name),
        _session_information(directory, name), downloads,
    )


def generation_error_fields(
    error: Exception, *, label: str = "ERROR",
) -> tuple[str, str, str, str, str, str]:
    status = f"❌ **{label}**: {error}\n\n**Traceback:**\n{traceback.format_exc()}"
    return status, "", "", "", "", ""
