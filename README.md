## Getting Started

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd <repo-folder>/ML
```

### 2. Set Up `.venv` and Install Dependencies for Each Folder
Run this from inside `ML` to create a `.venv` inside every subfolder that has a `requirements.txt` and install its packages:

```bash
find . -maxdepth 3 -name "requirements.txt" -print0 | while IFS= read -r -d '' req; do
  dir="$(dirname "$req")"
  python3 -m venv "$dir/.venv" && "$dir/.venv/bin/pip" install -r "$req"
done
```
*(Adjust `-maxdepth 3` if any `requirements.txt` sits in a deeper subfolder.)*

### 3. Run Code Inside a Folder
Activate that folder's `.venv` and run your script or notebook:

```bash
cd <folder-name>
source .venv/bin/activate
python3 <script-name>.py
```

When you're done working in that folder:
```bash
deactivate
```