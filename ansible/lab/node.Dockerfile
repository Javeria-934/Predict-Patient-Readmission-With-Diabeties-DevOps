# A practice machine: plain Ubuntu with SSH and Python, the only things Ansible needs.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server python3 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd /root/.ssh && chmod 700 /root/.ssh
EXPOSE 22
# Wait for the control machine's public key, allow it to log in, then start SSH.
CMD ["sh", "-c", "while [ ! -f /keys/id_ed25519.pub ]; do sleep 1; done; cp /keys/id_ed25519.pub /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys; exec /usr/sbin/sshd -D -e"]
