# Fault injection in a neural network

## The case

A cloud provider runs a neural-network service that recognises handwritten
digits. An application sends an image and receives a label from 0 to 9. The
provider wants to know whether a fault in the model's memory could make the
service return wrong labels.

Your goal is to reduce the model's accuracy by changing bits in its stored
parameters. You will simulate these faults in Python and compare predictions
before and after each change. Every test uses the same images and starts with
a fresh copy of the original model.

The notebook begins with a complete example of one bit flip. You will then
compare different faults and use the results to decide what to try next. The
supplied Python code loads the model, changes the bits and draws the figures.

## What you will learn

By the end of the main exercise, you will be able to:

- explain how a bit flip in a stored model parameter can cause incorrect predictions;
- investigate how bit position, flip direction and the choice of parameter affect the model's accuracy;
- use your findings to choose further faults to test, make predictions and explain the results.

The optional challenges explore how a fault can make the model favour one digit,
and how a second fault can increase or reduce the errors caused by the first.

## The model

All experiments use the same pretrained LeNet-5-style network and handwritten
digits from MNIST. For each image, the model calculates ten scores, one for
each digit. The digit with the highest score is its prediction.

The model uses stored numbers called weights and biases in these calculations.
A weight scales an input to a unit; a bias is added to the weighted inputs.
Changing one of these numbers can change the final scores. The notebook
introduces this calculation and follows one changed bit through to an
incorrect prediction. Accuracy is the fraction of images classified correctly.
The original model gets 493 of the 500 test images right, giving 98.6% accuracy.

The full model processes each image through:

```text
28 x 28 image -> convolution -> pooling -> convolution -> pooling
              -> 120 features -> 84 hidden units -> 10 digit scores
```

To keep repeated tests fast, the first part of the model has already processed
the 500 test images. Its outputs, the 120 features for each image, are supplied
with the exercise. You inject faults into the final two layers:

```text
120 features -> 84 ReLU units -> 10 outputs
```

These layers contain 11,014 parameters stored as 32-bit floating-point
numbers, or FP32. The notebook introduces the parts of an FP32 number when
you inspect your first fault.

## How faults are simulated

The code flips a selected parameter bit before running the model on all 500
images. This changes a `0` to a `1`, or a `1` to a `0`, just as a bit error in
stored memory would. The changed value remains in place for that test. The
next test starts from the original parameters.

Task 1 changes one bit per test. The optional Task 2 changes two bits and
compares their effects separately and together.

## The notebook

Open [`fia_nn_lab.ipynb`](fia_nn_lab.ipynb) and begin with Setup. The main
exercise is:

1. Run the provided example and inspect what one bit flip changes.
2. In Task 1A, compare the effect of each of the 32 bit positions.
3. In Task 1B, compare model layers, flip directions and ways of choosing
   parameters. Inspect one fault in detail, then try a comparison of your own.

After Task 1B, you can finish or choose an optional challenge. Task 1C asks
you to find a fault that makes the model favour a chosen digit. Task 2
examines what happens when two bits change. Task 2 can be explored without
completing Task 1C.

Keep your observations beside the figures or discuss them with a partner.
All code you need to complete is in the notebook.

## Setup

Choose the row that matches your environment, then follow that route.

| Your environment | Setup route | Open the notebook with |
| --- | --- | --- |
| macOS, on an Apple Silicon or Intel Mac | [Local setup](#local-setup), macOS/Linux commands | JupyterLab or VS Code |
| Linux desktop or laptop | [Local setup](#local-setup), macOS/Linux commands | JupyterLab or VS Code |
| Windows, using PowerShell or Command Prompt | [Local setup](#local-setup), Windows commands | JupyterLab or VS Code |
| Anaconda or Miniconda already installed | Conda instructions under [Other environments](#other-environments) | JupyterLab or VS Code |
| Windows Subsystem for Linux (WSL) | WSL instructions under [Other environments](#other-environments) | JupyterLab or VS Code in WSL |
| University JupyterHub or an existing Jupyter service | University instructions under [Other environments](#other-environments) | The provided browser interface |
| Google Colab | Colab instructions under [Other environments](#other-environments) | Colab in your browser |

The lab runs on a CPU. The model and test data are included; there is no
training step or dataset download. A local installation needs internet access
to install the Python packages, then can run offline. Hosted services need
an internet connection while you use them.

### Local setup

#### 1. Get the complete exercise folder

Clone the course repository, or download and extract its ZIP archive. Keep
the whole `practical-8-faults-nn` folder together: the notebook imports the
supplied Python files and reads the files in `artifacts/`.

Open a terminal in the folder containing this README, `requirements.txt` and
`fia_nn_lab.ipynb`. In this repository, from the repository root, run:

```sh
cd practical-8-faults-nn
```

If your course copy uses a different directory layout, locate the folder
containing these files instead. On Windows you can open that folder in File
Explorer and choose **Open in Terminal**, or type `cmd` in its address bar.
When typing a full path, put it in quotes if it contains spaces. In Command
Prompt, use `cd /d "C:\path\to\practical-8-faults-nn"` to also change drives.

#### 2. Create a Python environment

Use a standard CPython installation; Python 3.11–3.14 is the recommended
range for these instructions. For a new environment, Python 3.12 or 3.13
is a suitable choice. Check the version before creating the environment.
If several versions are installed, use the chosen executable, such as
`python3.12` on macOS/Linux or `py -3.12` on Windows, for the version check
and the command that creates `.venv`.

**macOS or Linux — Terminal**

```sh
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

On macOS, Python is available from the [official macOS downloads](https://www.python.org/downloads/macos/).
The universal installer supports Apple Silicon and Intel Macs. On Linux,
use your distribution's Python packages. If Ubuntu or Debian reports that
`venv` or `ensurepip` is missing, install its environment support, then retry:

```sh
sudo apt update
sudo apt install python3-venv python3-pip
```

**Windows — PowerShell or Command Prompt**

```powershell
py --version
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py` is unavailable but `python --version` reports the intended Python
version, use `python -m venv .venv` for the second command. If neither command
works, install Python using the [official Windows instructions](https://docs.python.org/3/using/windows.html),
then reopen the terminal. The remaining commands use the Python executable
inside `.venv` and work in both PowerShell and Command Prompt.

These commands call the environment's Python directly. You do not need to
activate it or change PowerShell's execution policy. See the
[Python virtual environment documentation](https://docs.python.org/3/library/venv.html#how-venvs-work)
for how this works.

Run the installation steps once. When returning to the lab, use the same
environment and proceed to your chosen opening method below.

#### 3. Choose how to open the notebook

**Option A: JupyterLab in a browser**

From the `practical-8-faults-nn` folder, run the command for your system.

macOS or Linux:

```sh
.venv/bin/python -m jupyter lab fia_nn_lab.ipynb
```

Windows, in either PowerShell or Command Prompt:

```powershell
.\.venv\Scripts\python.exe -m jupyter lab fia_nn_lab.ipynb
```

JupyterLab should open in your browser. Otherwise, copy the complete
`http://localhost:...` or `http://127.0.0.1:...` address from the terminal,
including its token, into the browser. Use the printed address: the port
may differ between runs. Double-click `fia_nn_lab.ipynb` in the file list
if it is not already open. If prompted for a kernel, choose **Python 3
(ipykernel)**. This follows the [JupyterLab startup workflow](https://jupyterlab.readthedocs.io/en/stable/getting_started/starting.html).

Keep that terminal open during the session. To finish, save the notebook,
return to the terminal and press **Ctrl+C**, then confirm shutdown if asked.
Next time, enter the same folder and run the same launch command.

**Option B: VS Code**

1. Open the `practical-8-faults-nn` folder in the desktop version of VS Code.
2. Install Microsoft's **Python** and **Jupyter** extensions.
3. Open `fia_nn_lab.ipynb` and click **Select Kernel** at the top right.
4. Choose **Python Environments** and the interpreter in this folder's
   `.venv`. If recent kernels appear first, choose **Select Another Kernel**.

The interpreter path ends in `.venv/bin/python` on macOS/Linux or
`.venv\Scripts\python.exe` on Windows. VS Code starts the kernel for you;
you can run the notebook without starting JupyterLab separately. The
[VS Code kernel guide](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)
explains the available kernel sources.

#### 4. Check the environment and run the lab

Run the Python cell under **Setup** with **Shift+Enter**, then continue from
top to bottom. Setup loads the model and may finish without displaying
anything. The next code cell should show the model information, example
images and an original accuracy of **98.6%**. The worked bit-flip example
then gives **88.8%** accuracy.

Run the worked example and Task 1A as provided. In Task 1B, complete the
`...` entries before running its result cells. Tables and figures appear
below the cells that produce them.

Save with **Cmd+S** on macOS or **Ctrl+S** on Windows/Linux. Restarting the
kernel clears variables from memory: rerun Setup and the preceding code
cells before continuing. Old outputs remain visible until their cells are
rerun or you clear the notebook's outputs.

### Other environments

<details>
<summary>Anaconda or Miniconda</summary>

Use a terminal where `conda` is available; on Windows, Anaconda Prompt is
a convenient choice. Enter the `practical-8-faults-nn` folder, then create
a dedicated environment:

```sh
conda create -n fia-nn python=3.12 pip
conda activate fia-nn
python -m pip install -r requirements.txt
python -m jupyter lab fia_nn_lab.ipynb
```

For later sessions, activate `fia-nn`, enter the exercise folder and run
the last command. In VS Code, select the `fia-nn` Conda environment as the
notebook kernel. This route replaces the `.venv` installation steps.
Conda documents this installation order in its
[guide to using pip in an environment](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html#using-pip-in-an-environment).

</details>

<details>
<summary>Windows Subsystem for Linux (WSL)</summary>

If you already use WSL, open its Linux terminal and follow the macOS/Linux
commands above. Keep a copy of the repository in your Linux home directory
and create `.venv` there. A Windows-created virtual environment cannot be
reused as a Linux environment.

For VS Code, use its **WSL** extension to open the Linux copy of the folder,
then select the Python environment inside WSL. See the
[VS Code WSL guide](https://code.visualstudio.com/docs/remote/wsl).

</details>

<details>
<summary>University JupyterHub, a managed computer, or an existing Jupyter service</summary>

On a managed desktop, use the local instructions if you can create an
environment in your own files. For a university Jupyter service:

1. Copy or upload the complete exercise folder into your writable space on
   the server, including the helper `.py` files and `artifacts/`.
2. Open `fia_nn_lab.ipynb` through that service and select a Python kernel.
3. Run Setup. If NumPy or Matplotlib is missing and the service permits
   package installation, run this in a temporary notebook cell:

```python
%pip install "numpy>=1.24,<3" "matplotlib>=3.7,<4"
```

`%pip` installs into the current notebook kernel's environment. Restart
the kernel if prompted, then run Setup again. The existing service already
provides the notebook interface. If package installation is restricted,
ask the course staff which Python environment to use.

If Python cannot find `fia_lab.py`, check the working folder with
`from pathlib import Path; print(Path.cwd())`. Use
`%cd "/path/to/practical-8-faults-nn"` in a temporary cell, replacing the path
with the exercise folder on that server. These notebook commands are described in the
[IPython magic command reference](https://ipython.readthedocs.io/en/stable/interactive/magics.html).

</details>

<details>
<summary>Google Colab</summary>

This is an optional hosted route. Use a standard CPU runtime.

1. Open Colab and upload `fia_nn_lab.ipynb` using **File → Open notebook**.
2. On your computer, create `practical-8-faults-nn.zip` with a top-level
   `practical-8-faults-nn/` folder containing the lab's Python files and
   `artifacts/`. Leave out `.venv` and `.ipynb_checkpoints/`.
3. Upload the ZIP through Colab's **Files** panel. Add the following cell
   before the lab's Setup cell and run it:

```python
from zipfile import ZipFile

with ZipFile("/content/practical-8-faults-nn.zip") as archive:
    archive.extractall("/content")

%cd /content/practical-8-faults-nn
%pip install "numpy>=1.24,<3" "matplotlib>=3.7,<4"
```

If installation asks you to restart the runtime, do so, then run
`%cd /content/practical-8-faults-nn` before the original Setup cell. If that
folder no longer exists, upload and extract the ZIP again. Files uploaded
into a Colab runtime are temporary; a new runtime needs the files again.
Continue from Setup and save or download your notebook separately. The
[Colab FAQ](https://research.google.com/colaboratory/faq.html) explains runtime
and notebook storage.

</details>

### When something goes wrong

<details>
<summary>Check the Python environment and file locations</summary>

Run this in a temporary notebook cell:

```python
import sys
from pathlib import Path

print(sys.executable)
print(Path.cwd())
```

For a local `.venv` installation, the first line should point into your
exercise folder's `.venv`. For Conda or a hosted service, it should identify
the environment you selected. The working folder should contain `fia_lab.py`
and `artifacts/`.

| Symptom | What to check |
| --- | --- |
| `requirements.txt` or the notebook cannot be found | Enter the exercise folder before running the commands. Extract downloaded ZIPs first. |
| `No module named numpy` or `matplotlib` | Install `requirements.txt` with the selected environment's Python, then select that environment as the kernel. In a hosted notebook, use the `%pip` command above. |
| A local kernel cannot start because `ipykernel` is missing | Run the requirements installation command with that environment's Python. On a hosted service without a working Python kernel, select the course-provided kernel or contact course staff. |
| `No module named fia_lab` | Keep the helper Python files beside the notebook and check the working folder. |
| Missing files under `artifacts/` | Obtain the complete exercise folder; downloading only the `.ipynb` file is insufficient. |
| PowerShell reports that scripts are disabled | Use the direct `.\.venv\Scripts\python.exe` commands above; `Activate.ps1` is not needed. |
| Pip reports an externally managed environment or a system-directory permission error | Create `.venv` in a folder you own and use its Python for installation. |
| A browser tab cannot connect | Keep the JupyterLab terminal running and use the full address from its latest output. |
| The notebook says a variable such as `lab` is undefined | Run Setup and the earlier code cells in order, especially after restarting the kernel. |
| A task fails at an unfinished `...` or empty list | Complete that task's settings before running the following cells. |
| Results still appear after restarting the kernel | Those are saved outputs. Rerun the cells to refresh them, or clear outputs. |
| Package installation fails on a managed machine | Use the course-provided environment, or give course staff the installation error. |

</details>

<details>
<summary>The environment does not appear in the kernel picker</summary>

After installation, reopen the exercise folder in VS Code or refresh your
Jupyter interface. If it still cannot find the environment, register it as
a named kernel.

macOS or Linux:

```sh
.venv/bin/python -m ipykernel install --user --name fia-nn --display-name "Python (FIA-NN)"
```

Windows:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name fia-nn --display-name "Python (FIA-NN)"
```

For Conda, activate `fia-nn` first and use `python` in place of the `.venv`
executable. Refresh the kernel list and select **Python (FIA-NN)**. In VS Code,
this appears under **Jupyter Kernels**. If you later move the exercise folder
or recreate its environment, repeat this registration with the new Python.
See the [IPython kernel installation guide](https://ipython.readthedocs.io/en/stable/install/kernel_install.html).

</details>


## Files

| File | Purpose |
| --- | --- |
| [`fia_nn_lab.ipynb`](fia_nn_lab.ipynb) | Instructions, experiments and space for notes. |
| [`fia_lab.py`](fia_lab.py) | Model evaluation, result tables and figures. |
| [`campaign_types.py`](campaign_types.py) | Experiment settings and allowed choices. |
| [`campaign_engine.py`](campaign_engine.py) | Bit operations and parameter selection. |
| [`artifacts/`](artifacts/) | Fixed model parameters, features, labels and example images. |
