#!/bin/zsh
set -e
PROJECT_DIR="${0:A:h:h}"
cd "$PROJECT_DIR"
if [[ ! -x .venv-app/bin/python ]]; then
  echo 'Önce app/README.md içindeki uygulama kurulumunu tamamlayın.'
  read -r '?Kapatmak için Enter: '
  exit 1
fi
echo 'Uygulama: http://127.0.0.1:8501'
echo 'Durdurmak için Ctrl+C.'
exec .venv-app/bin/python -m streamlit run app/streamlit_app.py --server.port 8501
