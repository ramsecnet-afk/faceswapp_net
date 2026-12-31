"""
RunPod Faceswapp Net - Todo el cómputo pesado en RunPod, resultados locales
Basado en Predicas_asr/02_runpod.py con tope de gasto 2 USD

Uso:
  python runpod/runpod_faceswap.py               # crea pod, sube people+video, procesa, baja outputs/, destruye
  python runpod/runpod_faceswap.py --kill        # destruye pod guardado en logs/pod.json
  python runpod/runpod_faceswap.py --status      # muestra estado
  python runpod/runpod_faceswap.py --people-dir ./inputs/people --video-input ./inputs/video.mp4

Todo el procesamiento de landmarks, 200 imgs, PNG sin fondo, modelo y video ocurre en GPU RunPod.
Local solo quedan resultados en outputs/ (dataset, pesos, logs, mp4).
"""
import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

WORK = Path(__file__).parent.parent
PROJECT_NAME = WORK.name
REMOTE_RESULTS_TAR = "faceswapp_net_results.tar.gz"
KEY_FILE = Path.home() / '.ssh/runpod_predicas'
KNOWN = WORK / 'runpod/logs/known_hosts'
STATE = WORK / 'runpod/logs/pod.json'
# Imagen con CUDA 12.1 y pytorch preinstalado
IMAGE = 'runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04'
GPUS_PREFERENCE = [
    'NVIDIA GeForce RTX 4090',  # 0.44 $/h, ideal <2$
    'NVIDIA RTX A4000',         # 0.39 $/h
    'NVIDIA RTX A4500',
    'NVIDIA GeForce RTX 3090',  # 0.22 $/h aprox
    'NVIDIA RTX 4000 Ada Generation',
    'NVIDIA A40',
]
BUDGET = 2.0            # USD tope duro pedido por usuario
MAX_RATE = 1.5          # USD/h máximo permitido (evita A100 80GB caro a menos que sea necesario)
CONTAINER_DISK = 50     # GB

raise SystemExit("Lanzador suspendido: revisar credenciales, autorización de tarifa y control de gasto antes de crear pods.")

def gql(query, variables=None):
    raise SystemExit("Acceso al proveedor suspendido")

def terminate(pod_id):
    raise SystemExit("Terminación suspendida; se conserva el estado local")

def create_pod():
    pub = KEY_FILE.with_suffix('.pub').read_text().strip() if KEY_FILE.with_suffix('.pub').exists() else None
    if not pub:
        # generar clave si no existe
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ssh-keygen','-t','ed25519','-f',str(KEY_FILE),'-N',''], check=True)
        pub = KEY_FILE.with_suffix('.pub').read_text().strip()

    boot = (
        'ssh-keygen -A >/dev/null 2>&1; mkdir -p /root/.ssh && '
        f'echo "{pub}" >> /root/.ssh/authorized_keys && chmod 700 /root/.ssh && '
        'chmod 600 /root/.ssh/authorized_keys && '
        '(command -v sshd >/dev/null || (apt-get update -qq && apt-get install -y -qq openssh-server)) && '
        'mkdir -p /run/sshd /workspace/in /workspace/out && /usr/sbin/sshd && sleep infinity'
    )
    last=None
    for gpu in GPUS_PREFERENCE:
        try:
            data = gql('''mutation($i:PodFindAndDeployOnDemandInput){podFindAndDeployOnDemand(input:$i){
                id costPerHr machine{gpuDisplayName}}}''',
                {'i': dict(
                    cloudType='ALL', gpuCount=1, gpuTypeId=gpu, name='faceswapp-net',
                    imageName=IMAGE, containerDiskInGb=CONTAINER_DISK, volumeInGb=0,
                    minVcpuCount=8, minMemoryInGb=24,
                    ports='22/tcp', dockerArgs="bash -c '" + boot.replace("'", "'\\''") + "'"
                )})
        except Exception as exc:
            last=f'{gpu}: {exc}'
            print('sin disponibilidad', last, flush=True)
            continue
        pod=data['podFindAndDeployOnDemand']
        (WORK/'runpod/logs').mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(dict(id=pod['id'], rate=pod['costPerHr'], t0=time.time())))
        if pod['costPerHr'] > MAX_RATE:
            print(f"{gpu} demasiado caro {pod['costPerHr']} > {MAX_RATE}, destruyendo", flush=True)
            terminate(pod['id'])
            last=f'{gpu}: {pod["costPerHr"]} USD/h demasiado caro'
            continue
        print(f'pod {pod["id"]} {pod.get("machine",{}).get("gpuDisplayName")} {pod["costPerHr"]} USD/h', flush=True)
        return pod
    raise SystemExit('No se pudo crear pod: '+str(last))

def watchdog(pod_id, rate, t0):
    while True:
        time.sleep(20)
        spent = (time.time()-t0)/3600*rate
        if spent >= BUDGET:
            print(f'TOPE {BUDGET} USD ALCANZADO ({spent:.2f} USD): destruyendo pod', flush=True)
            try:
                terminate(pod_id)
            finally:
                os._exit(3)

def wait_ssh(pod_id):
    # Soporta tanto direct IP como proxy SSH (community cloud)
    for _ in range(120):
        time.sleep(10)
        try:
            pod = gql('query($i:PodFilter){pod(input:$i){desiredStatus runtime{ports{ip isIpPublic privatePort publicPort}} ssh{proxy{host port username} direct{host port}}}}',
                      {'i': {'podId': pod_id}})['pod']
        except Exception as e:
            # fallback sin ssh field si API no lo soporta
            print(f"Intento ssh query falló {e}, reintentando sin ssh...", flush=True)
            try:
                pod = gql('query($i:PodFilter){pod(input:$i){desiredStatus runtime{ports{ip isIpPublic privatePort publicPort}}}}',
                          {'i': {'podId': pod_id}})['pod']
                pod['ssh'] = {}
            except Exception as e2:
                print(f"Segundo intento falló {e2}", flush=True)
                time.sleep(5)
                continue
        runtime = (pod or {}).get('runtime') or {}
        ssh_info = (pod or {}).get('ssh') or {}
        proxy = (ssh_info.get('proxy') or {})
        if proxy.get('host') and proxy.get('username'):
            host = proxy['host']
            port = str(proxy.get('port',22))
            user = proxy['username']
            print(f"Probando proxy ssh {user}@{host}:{port}", flush=True)
            probe = subprocess.run(ssh_proxy(host,port,user)+['true'], capture_output=True, timeout=40, check=False)
            if probe.returncode==0:
                print(f"proxy ssh listo {user}@{host}:{port}", flush=True)
                return host, port, user
            else:
                print(f"proxy ssh aún no listo, ret {probe.returncode}", flush=True)
        for p in runtime.get('ports') or []:
            if p['privatePort']==22 and p['isIpPublic']:
                host, port = p['ip'], str(p['publicPort'])
                probe = subprocess.run(ssh(host,port)+['true'], capture_output=True, timeout=40, check=False)
                if probe.returncode==0:
                    return host, port, 'root'
        print('esperando pod/ssh...', flush=True)
    raise SystemExit('Pod no abrió ssh a tiempo')

def ssh(host,port,user='root'):
    return ['ssh','-i',str(KEY_FILE),'-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=accept-new',
            '-o',f'UserKnownHostsFile={KNOWN}','-o','ConnectTimeout=15','-o','ServerAliveInterval=30',
            '-p',port,f'{user}@{host}']

def ssh_proxy(host,port,user):
    return ssh(host,port,user=user)

def sh(host,port,cmd,user='root',**kw):
    return subprocess.run(ssh(host,port,user=user)+[cmd], check=kw.pop("check", True), **kw)

def sh_proxy(host,port,user,cmd,**kw):
    return subprocess.run(ssh_proxy(host,port,user)+[cmd], check=kw.pop("check", True), **kw)

def pipe_tar(src_cmd, dst_cmd):
    a = subprocess.Popen(src_cmd, stdout=subprocess.PIPE)
    b = subprocess.Popen(dst_cmd, stdin=a.stdout)
    a.stdout.close()
    return b.wait()==0 and a.wait()==0

def prepare_local_upload(people_src=None, video_src=None):
    """Prepara tar con people + video + codigo para subir a RunPod."""
    staging = WORK / 'runpod/logs/staging'
    staging.mkdir(parents=True, exist_ok=True)
    # Crear estructura in/
    in_dir = staging / 'in'
    in_dir.mkdir(exist_ok=True)
    # Copiar people
    people_src = Path(people_src) if people_src is not None else WORK / "inputs" / "people"
    people_dst = in_dir / 'people'
    if people_dst.exists():
        shutil.rmtree(people_dst)
    if people_src.exists():
        shutil.copytree(people_src, people_dst)
        print(f"people copiado: {len(list(people_dst.rglob('*')))} archivos")
    # Copiar video base
    video_src = Path(video_src) if video_src is not None else WORK / "inputs" / "video.mp4"
    if video_src.exists():
        shutil.copy(video_src, in_dir / 'video.mp4')
        print(f"video copiado: {video_src.stat().st_size/1e6:.1f} MB")
    # Copiar proyecto (sin outputs pesados)
    proj_tar = staging / f'{PROJECT_NAME}.tar'
    # usar tar excluyendo outputs y .venv
    subprocess.run(['tar','-cf',str(proj_tar),'-C',str(WORK.parent),f'--exclude={PROJECT_NAME}/outputs',f'--exclude={PROJECT_NAME}/.venv',f'--exclude={PROJECT_NAME}/runpod/logs',PROJECT_NAME], check=True)
    print(f"codigo empaquetado: {proj_tar.stat().st_size/1e6:.1f} MB")
    return staging

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lanzador RunPod suspendido de Faceswapp Net")
    parser.add_argument("--people-dir", type=Path, default=WORK / "inputs" / "people")
    parser.add_argument("--video-input", type=Path, default=WORK / "inputs" / "video.mp4")
    parser.add_argument("--kill", action="store_true", help="Termina el pod guardado en runpod/logs/pod.json")
    parser.add_argument("--status", action="store_true", help="Muestra el estado del pod guardado")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.kill:
        if STATE.exists():
            terminate(json.loads(STATE.read_text())['id'])
        else:
            print('no hay pod guardado')
        return
    if args.status:
        if STATE.exists():
            pod_id = json.loads(STATE.read_text())['id']
            pod = gql('query($i:PodFilter){pod(input:$i){id desiredStatus costPerHr runtime{uptimeInSeconds}}}', {'i':{'podId':pod_id}})['pod']
            print(json.dumps(pod, indent=2))
        else:
            print('no hay pod activo')
        return

    if STATE.exists():
        print("Pod ya existe en runpod/logs/pod.json, intentando reusar...", flush=True)
        try:
            existing = json.loads(STATE.read_text())
            pod_id_existing = existing['id']
            # verificar que pod sigue vivo
            pod_check = gql('query($i:PodFilter){pod(input:$i){id desiredStatus}}', {'i':{'podId':pod_id_existing}})['pod']
            if pod_check and pod_check.get('desiredStatus') in ('RUNNING','PENDING'):
                print(f"Reusando pod existente {pod_id_existing}", flush=True)
                pod = {'id': pod_id_existing, 'costPerHr': existing.get('rate',0.22)}
                # no crear nuevo, saltar a staging y ssh
                staging = prepare_local_upload(args.people_dir, args.video_input)
                # ir directo a watchdog y ssh logic (duplicar)
                pod_id, t0 = pod['id'], existing.get('t0', time.time())
                threading.Thread(target=watchdog, args=(pod_id, pod['costPerHr'], t0), daemon=True).start()
                try:
                    ssh_result = wait_ssh(pod_id)
                    if len(ssh_result)==3:
                        host, port, user = ssh_result
                    else:
                        host, port = ssh_result
                        user='root'
                    print(f'ssh listo {user}@{host}:{port}; subiendo codigo + dataset (resume)', flush=True)
                    start = time.time()
                    ok1 = pipe_tar(['tar','-cf','-','-C',str(staging), f'{PROJECT_NAME}.tar', 'in'],
                                   ssh(host,port,user)+[f'tar -xf - -C /workspace && mkdir -p /workspace/{PROJECT_NAME} && tar -xf /workspace/{PROJECT_NAME}.tar -C /workspace && rm /workspace/{PROJECT_NAME}.tar && mv /workspace/in /workspace/in_tmp && mkdir -p /workspace/in && mv /workspace/in_tmp/* /workspace/in/ 2>/dev/null || true && mv /workspace/in_tmp /workspace/in 2>/dev/null || true; ls -lh /workspace/'])
                    if not ok1:
                        raise SystemExit('Fallo subida de codigo/dataset')
                    print(f"subido en {time.time()-start:.0f}s", flush=True)
                    subprocess.run(ssh(host,port,user)+[f'mkdir -p /workspace/{PROJECT_NAME}/runpod'], check=True)
                    sh(host,port,f'cat > /workspace/{PROJECT_NAME}/runpod/remote_pipeline.sh && chmod +x /workspace/{PROJECT_NAME}/runpod/remote_pipeline.sh', user=user,
                       input=(WORK/'runpod/remote_pipeline.sh').read_bytes(), check=True)
                    sh(host,port,f'nohup bash /workspace/{PROJECT_NAME}/runpod/remote_pipeline.sh > /workspace/run.out 2>&1 & echo $! > /tmp/pid', user=user)
                    done=False
                    for _ in range(600):
                        time.sleep(15)
                        r = sh(host,port,'tail -n 30 /workspace/run.out', user=user, capture_output=True, text=True)
                        tail = r.stdout.strip().splitlines()
                        if tail:
                            for line in tail[-8:]:
                                print(f"[REMOTE] {line}", flush=True)
                        if 'FULL_PIPELINE_DONE' in r.stdout:
                            done=True
                            break
                    print("Descargando resultados...", flush=True)
                    out_local = WORK / 'outputs'
                    out_local.mkdir(parents=True, exist_ok=True)
                    local_tar = WORK / 'runpod/logs/faceswap_results_remote.tar.gz'
                    pipe_tar(ssh(host,port,user)+[f'cat /workspace/out/{REMOTE_RESULTS_TAR}'],
                             ['sh','-c',f'cat > {local_tar}'])
                    if local_tar.exists():
                        print(f"Resultados tar {local_tar.stat().st_size/1e6:.1f} MB descargado")
                        subprocess.run(['tar','-xzf',str(local_tar),'-C',str(WORK)], check=True)
                    pipe_tar(ssh(host,port,user)+['tar -cf - -C /workspace/out .'],
                             ['tar','-xf','-','-C',str(out_local)])
                    remote_log = WORK / 'runpod/logs/runpod_full.log'
                    remote_log.write_bytes(sh(host,port,'cat /workspace/run.out', user=user, capture_output=True).stdout)
                    spent = (time.time()-t0)/3600*pod['costPerHr']
                    print(f"Gasto estimado: {spent:.3f} USD", flush=True)
                    terminate(pod_id)
                    return
                except (OSError, ValueError, subprocess.SubprocessError) as e:
                    raise SystemExit("Reutilización fallida; se conserva el estado") from e
            else:
                raise SystemExit("Estado remoto sin confirmar; alta bloqueada")
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            raise SystemExit("Consulta fallida; se conserva el estado") from e

    staging = prepare_local_upload(args.people_dir, args.video_input)
    pod = create_pod()
    pod_id, t0 = pod['id'], time.time()
    threading.Thread(target=watchdog, args=(pod_id, pod['costPerHr'], t0), daemon=True).start()
    try:
        # Soporta proxy: retorna host,port,user
        ssh_result = wait_ssh(pod_id)
        if len(ssh_result)==3:
            host, port, user = ssh_result
        else:
            host, port = ssh_result
            user='root'
        print(f'ssh listo {user}@{host}:{port}; subiendo codigo + dataset', flush=True)
        # Subir faceswap_yeshua.tar + in/
        start = time.time()
        # subir codigo
        ok1 = pipe_tar(['tar','-cf','-','-C',str(staging), f'{PROJECT_NAME}.tar', 'in'],
                       ssh(host,port,user)+[f'tar -xf - -C /workspace && mkdir -p /workspace/{PROJECT_NAME} && tar -xf /workspace/{PROJECT_NAME}.tar -C /workspace && rm /workspace/{PROJECT_NAME}.tar && mv /workspace/in /workspace/in_tmp && mkdir -p /workspace/in && mv /workspace/in_tmp/* /workspace/in/ 2>/dev/null || true && mv /workspace/in_tmp /workspace/in 2>/dev/null || true; ls -lh /workspace/'])
        if not ok1:
            raise SystemExit('Fallo subida de codigo/dataset')
        print(f"subido en {time.time()-start:.0f}s", flush=True)

        # Subir remote pipeline script (por si acaso actualizado local)
        subprocess.run(ssh(host,port,user)+[f'mkdir -p /workspace/{PROJECT_NAME}/runpod'], check=True)
        sh(host,port,f'cat > /workspace/{PROJECT_NAME}/runpod/remote_pipeline.sh && chmod +x /workspace/{PROJECT_NAME}/runpod/remote_pipeline.sh', user=user,
           input=(WORK/'runpod/remote_pipeline.sh').read_bytes(), check=True)
        # Lanzar pipeline
        sh(host,port,f'nohup bash /workspace/{PROJECT_NAME}/runpod/remote_pipeline.sh > /workspace/run.out 2>&1 & echo $! > /tmp/pid', user=user)

        # Esperar y mostrar logs
        done=False
        for _ in range(600): # hasta 600*15s = 2.5h pero watchdog cortará en 2$
            time.sleep(15)
            r = sh(host,port,'tail -n 30 /workspace/run.out', user=user, capture_output=True, text=True)
            tail = r.stdout.strip().splitlines()
            if tail:
                for line in tail[-8:]:
                    print(f"[REMOTE] {line}", flush=True)
            if 'FULL_PIPELINE_DONE' in r.stdout:
                done=True
                break
            if sh(host,port,'cat /workspace/run.out | grep -q FULL_PIPELINE_DONE; echo $?', user=user).returncode==0:
                done=True
                break
            alive = sh(host,port,'ps aux | grep remote_pipeline | grep -v grep', user=user, capture_output=True, text=True)
            if not alive.stdout.strip() and not done:
                print("remote_pipeline terminó, revisando log completo...", flush=True)
                full = sh(host,port,'cat /workspace/run.out', user=user, capture_output=True, text=True).stdout
                print(full[-4000:], flush=True)
                break

        # Descargar resultados
        print("Descargando resultados...", flush=True)
        out_local = WORK / 'outputs'
        out_local.mkdir(parents=True, exist_ok=True)
        sh(host,port,'ls -lh /workspace/out/', user=user, capture_output=True, text=True)
        local_tar = WORK / 'runpod/logs/faceswap_results_remote.tar.gz'
        pipe_tar(ssh(host,port,user)+[f'cat /workspace/out/{REMOTE_RESULTS_TAR}'],
                 ['sh','-c',f'cat > {local_tar}'])
        if local_tar.exists():
            print(f"Resultados tar {local_tar.stat().st_size/1e6:.1f} MB descargado, extrayendo a outputs/")
            subprocess.run(['tar','-xzf',str(local_tar),'-C',str(WORK)], check=True)
        pipe_tar(ssh(host,port,user)+['tar -cf - -C /workspace/out .'],
                 ['tar','-xf','-','-C',str(out_local)])

        logs_dir = WORK / 'runpod/logs'
        remote_log = logs_dir / 'runpod_full.log'
        remote_log.write_bytes(sh(host,port,'cat /workspace/run.out', user=user, capture_output=True).stdout)

        print(f"Resultados locales en {out_local}", flush=True)
        print(f" - dataset: {list((out_local/'dataset').glob('*'))[:5]}")
        print(f" - videos: {list(out_local.glob('*.mp4'))}")
        print(f" - logs: {list(out_local.glob('*.log'))}")
        print(f" - tb_logs: {list((out_local/'tb_logs').glob('*')) if (out_local/'tb_logs').exists() else 'no tb'}")

        if not done:
            print("Pipeline no marcó FULL_PIPELINE_DONE, revisa runpod/logs/runpod_full.log", flush=True)

    finally:
        spent = (time.time()-t0)/3600*pod['costPerHr']
        print(f"Gasto estimado: {spent:.3f} USD (tope {BUDGET})", flush=True)
        terminate(pod_id)

if __name__=='__main__':
    main()
