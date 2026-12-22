# Ansible: install monitoring

`install_monitoring.yml` sets up monitoring on every machine listed in `inventory.ini`:

- **htop** and **sysstat** (`iostat`), to check CPU, memory and disk by hand
- **Prometheus Node Exporter**, which publishes the machine's measurements at `http://<machine>:9100/metrics`
- a check that the readmission app answers (`app_health_url` in the inventory)

Running it again changes nothing (`changed=0`): Ansible only acts when something is missing.

## Practice lab (no AWS needed)

Ansible does not run on Windows, so a container runs it. Two more containers play the servers. Needs Docker Desktop. From the project root:

```powershell
docker compose -f ansible/compose.yaml up -d --build                                    # start the lab
docker compose -f ansible/compose.yaml exec control ansible all -m ping                 # can Ansible reach both?
docker compose -f ansible/compose.yaml exec control ansible-playbook install_monitoring.yml
docker compose -f ansible/compose.yaml exec control ansible-playbook install_monitoring.yml   # again: changed=0
docker compose -f ansible/compose.yaml down -v                                          # remove the lab
```

The app check reports UP if the main project is running (`docker compose up -d`).

## On the AWS server

1. In `inventory.ini`, under `[ec2]`, remove the `#` and put in the server's public address.
2. Copy your key into the lab's key folder (never commit it):
   `docker compose -f ansible/compose.yaml cp C:\path\to\aws-key.pem control:/keys/aws-key.pem`
   then `docker compose -f ansible/compose.yaml exec control chmod 600 /keys/aws-key.pem`
3. Run only on that server: `... exec control ansible-playbook install_monitoring.yml --limit ec2`
4. Allow port 9100 in the security group only from your own IP address, if you want to see the measurements.
