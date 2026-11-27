# Putting CrowdCast online (PythonAnywhere, free)

The website runs `app.py` on PythonAnywhere's servers. You do these steps yourself
(Claude can't create accounts or log in for you). Replace `YOURNAME` with your
PythonAnywhere username everywhere below.

## 0. Before you start (on your laptop)

Commit and push the latest code, so GitHub has everything:

```
git status
git push
```

## 1. Make the account

Sign up at https://www.pythonanywhere.com (the free "Beginner" plan). Your site will be
`https://YOURNAME.pythonanywhere.com`.

## 2. Get the code onto PythonAnywhere

Open a **Bash console** (Dashboard > Consoles > Bash). Your GitHub repo is private, so pick one:

- **Option A (recommended): make a GitHub token.** On GitHub: Settings > Developer settings >
  Personal access tokens > Fine-grained tokens > Generate, with read-only access to the
  `crowdcast` repo. Then in the Bash console:
  ```
  git clone https://github.com/selopez06/crowdcast.git
  ```
  When it asks for a password, paste the token (not your GitHub password). Treat the token
  like a password: never put it in code or commit it.
- **Option B: upload a zip.** Zip these from `C:\forgeproj`: `app.py`, `templates/`,
  `static/`, `model.joblib`, `model_features.json`, `cities.csv`, `venues.csv`,
  `data/kworb_listeners.csv` (keep it inside a `data` folder), `requirements-web.txt`. Upload on the **Files** tab, then in Bash: `unzip crowdcast.zip -d crowdcast`

## 3. Install the libraries (virtual environment)

In the Bash console. Use the newest Python PythonAnywhere offers (check with `ls /usr/bin/python3.*`):

```
cd ~/crowdcast
python3.13 -m venv ~/crowdcast-venv
source ~/crowdcast-venv/bin/activate
pip install --no-cache-dir -r requirements-web.txt
```

`--no-cache-dir` saves disk space (the free plan has 512 MB). If an install fails because a
version isn't available for that Python, tell Claude the error before changing versions:
the model file only loads with **scikit-learn 1.9.1**.

## 4. Create the web app

Web tab > **Add a new web app** > Next > **Manual configuration** (NOT "Flask") > pick the
same Python version as step 3.

Then on the Web tab:
- **Virtualenv:** `/home/YOURNAME/crowdcast-venv`
- **Source code:** `/home/YOURNAME/crowdcast`
- **WSGI configuration file:** click the link, delete everything in it, and paste:
  ```
  import sys
  sys.path.insert(0, "/home/YOURNAME/crowdcast")  # where app.py lives
  from app import app as application  # PythonAnywhere looks for a variable called "application"
  ```
  Save.

## 5. Go live

Click the big green **Reload** button on the Web tab, then open `https://YOURNAME.pythonanywhere.com`.

If the page shows "Something went wrong": Web tab > **Error log** link. The last lines say what
failed (same as reading a traceback: bottom first).

## Updating the site later

After you push changes to GitHub:

```
cd ~/crowdcast
git pull
```

Then **Reload** on the Web tab. (If you used the zip option, upload the changed files instead.)

## Notes

- Free sites must be renewed: log in and click "Run until 3 months from today" on the Web tab
  every few months, or the site turns off.
- `debug=True` in `app.py` only applies when you run `python app.py` on your laptop.
  PythonAnywhere starts the app a different way, so the public site never shows debug pages.
- Anyone with the link can see the site. Keep the "placeholder model" label until the model is improved.
