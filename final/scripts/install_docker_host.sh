#!/usr/bin/env bash
# One-time host setup (Ubuntu 24.04): Docker Engine + compose plugin + NVIDIA Container Toolkit.
# Run on the host as a sudo user: bash scripts/install_docker_host.sh
set -euo pipefail

echo "== [1/5] Docker apt repository =="
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
CODENAME="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${CODENAME} stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

echo "== [2/5] NVIDIA Container Toolkit apt repository =="
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null

echo "== [3/5] Install packages =="
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin \
  nvidia-container-toolkit

echo "== [4/5] Configure NVIDIA runtime for Docker =="
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl enable --now containerd docker
sudo systemctl restart docker

echo "== [5/5] Add $USER to docker group =="
sudo usermod -aG docker "$USER"

echo
docker --version; docker compose version; nvidia-ctk --version | head -1
echo "INSTALL_DONE (log out/in, or use: sg docker -c \"...\")"
