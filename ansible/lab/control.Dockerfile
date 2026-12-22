# The machine that runs Ansible. Ansible does not run on Windows, so it runs in this container.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir ansible-core==2.22.1 \
    && ansible-galaxy collection install ansible.posix
WORKDIR /ansible
# Make an SSH key once and share its public half with the practice machines.
CMD ["sh", "-c", "[ -f /keys/id_ed25519 ] || ssh-keygen -q -t ed25519 -N '' -f /keys/id_ed25519; mkdir -p ~/.ssh && cp /keys/id_ed25519 ~/.ssh/ && chmod 600 ~/.ssh/id_ed25519; exec sleep infinity"]
