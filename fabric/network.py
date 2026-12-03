"""Manage a loopback-only Windows Fabric 2.5.16 audit network for one demo session."""
import json
import os
import shutil
import socket
import subprocess as sp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT/"network"
BIN = ROOT/"bin"
CHANNEL = "greenfed"
HOST = "127.0.0.1"
ORDER = f"{HOST}:17050"
BASE = dict(os.environ, FABRIC_CFG_PATH=str(ROOT/"config"), FABRIC_LOGGING_SPEC="info")
PROCS = []


def run(cmd, env=BASE, check=True):
    p = sp.run(list(map(str,cmd)), cwd=STATE, env=env, capture_output=True, timeout=90)
    output = (p.stdout+p.stderr).decode(errors="replace")
    if check and p.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} {' '.join(map(str,cmd[1:5]))}\n{output[-4500:]}")
    return p.returncode, output


def start(name, cmd, env):
    log = STATE/(name+".log")
    with log.open("wb") as f:
        p = sp.Popen(list(map(str,cmd)), cwd=STATE, env=env, stdin=sp.DEVNULL, stdout=f, stderr=f,
                     creationflags=sp.CREATE_NO_WINDOW)
    PROCS.append((p, log))


def ready(port):
    for _ in range(100):
        for p, log in PROCS:
            if p.poll() is not None:
                raise RuntimeError(f"{log.name}\n{log.read_text(errors='replace')[-4000:]}")
        try:
            with socket.create_connection((HOST,port),0.3):
                return
        except OSError:
            time.sleep(.25)
    raise RuntimeError(f"Service unavailable on {port}")


def orgpath(i):
    return STATE/"crypto"/"peerOrganizations"/f"org{i}.greenfed"


def policies(kind, entries):
    return {k:{"Type":kind,"Rule":v} for k,v in entries.items()}


def org(i):
    name = f"Org{i}MSP" if i else "OrdererMSP"
    root = orgpath(i) if i else STATE/"crypto/ordererOrganizations/greenfed"
    rules = {k:f"OR('{name}.{role}')" for k,role in
             (("Readers","member"),("Writers","member"),("Admins","admin"),("Endorsement","peer"))}
    entry = dict(Name=name,ID=name,MSPDir=str(root/"msp"),Policies=policies("Signature",rules))
    if i:
        entry["AnchorPeers"] = [dict(Host=HOST,Port=17051 if i==1 else 18051)]
    else:
        entry["OrdererEndpoints"]=[ORDER]
    return entry


def provision():
    STATE.mkdir(parents=True,exist_ok=True)
    crypt = STATE/"crypto"
    if not crypt.exists():
        spec=dict(OrdererOrgs=[dict(Name="Orderer",Domain="greenfed",EnableNodeOUs=True,
                                   Specs=[dict(Hostname="orderer",SANS=[HOST,"localhost"])])],
                  PeerOrgs=[dict(Name=f"Org{i}",Domain=f"org{i}.greenfed",EnableNodeOUs=True,
                                 Template=dict(Count=1,SANS=[HOST,"localhost"]),Users=dict(Count=4)) for i in (1,2)])
        (STATE/"crypto.yaml").write_text(json.dumps(spec))
        run([BIN/"cryptogen.exe","generate","--config=crypto.yaml","--output=crypto"])
    tls = crypt/"ordererOrganizations/greenfed/orderers/orderer.greenfed/tls"
    common = policies("ImplicitMeta",{"Readers":"ANY Readers","Writers":"ANY Writers","Admins":"MAJORITY Admins"})
    profile = dict(Policies=common,Capabilities={"V2_0":True}, Orderer=dict(OrdererType="etcdraft",
        EtcdRaft=dict(Consenters=[dict(Host=HOST,Port=17055,ClientTLSCert=str(tls/"server.crt"),
        ServerTLSCert=str(tls/"server.crt"))]), BatchTimeout="500ms",BatchSize=dict(MaxMessageCount=20,
        AbsoluteMaxBytes=10485760,PreferredMaxBytes=524288),Organizations=[org(0)],Capabilities={"V2_0":True},
        Policies=dict(common,BlockValidation=dict(Type="ImplicitMeta",Rule="ANY Writers"))),
        Application=dict(Organizations=[org(1),org(2)],Capabilities={"V2_5":True},Policies=dict(common,
        LifecycleEndorsement=dict(Type="ImplicitMeta",Rule="MAJORITY Endorsement"),
        Endorsement=dict(Type="ImplicitMeta",Rule="ANY Endorsement"))))
    if not (STATE/"channel.block").exists():
        (STATE/"configtx.yaml").write_text(json.dumps({"Profiles":{"GreenFed":profile}}))
        run([BIN/"configtxgen.exe","-configPath",STATE,"-profile","GreenFed","-channelID",CHANNEL,
             "-outputBlock","channel.block"])
    return tls


def peer_env(i, admin=False):
    domain=f"org{i}.greenfed"
    base=orgpath(i)
    port=17051 if i==1 else 18051
    msp=base/"users"/f"Admin@{domain}"/"msp" if admin else base/"peers"/f"peer0.{domain}"/"msp"
    addr=f"{HOST}:{port}"
    return dict(BASE,CORE_PEER_ID=f"peer{i}",CORE_PEER_ADDRESS=addr,CORE_PEER_LISTENADDRESS=addr,
        CORE_PEER_CHAINCODELISTENADDRESS=f"{HOST}:{port+1}",CORE_PEER_CHAINCODEADDRESS=f"{HOST}:{port+1}",
        CORE_PEER_LOCALMSPID=f"Org{i}MSP",CORE_PEER_MSPCONFIGPATH=str(msp),
        CORE_PEER_FILESYSTEMPATH=str(STATE/f"peer{i}"),CORE_PEER_GOSSIP_EXTERNALENDPOINT=addr,
        CORE_PEER_GOSSIP_BOOTSTRAP=addr,CORE_PEER_GOSSIP_USELEADERELECTION="false",
        CORE_PEER_GOSSIP_ORGLEADER="true",CORE_OPERATIONS_LISTENADDRESS=f"{HOST}:{port+3}",
        CORE_LEDGER_SNAPSHOTS_ROOTDIR=str(STATE/f"snapshots{i}"),CORE_CHAINCODE_EXTERNALBUILDERS="[]",CORE_PEER_TLS_ENABLED="false")


def network():
    import argparse
    from datetime import datetime, timezone
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",type=Path,help="Verify an existing private evidence folder")
    parser.add_argument("--screen",type=Path,help="Run the Phase 6 ledger comparison")
    args=parser.parse_args()
    for private in (STATE, ROOT.parent/"runs"/"phase5"):
        private.mkdir(parents=True,exist_ok=True)
        sp.run([shutil.which("pwsh") or "powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",str(ROOT/"private-folder.ps1"),
                "-Directory",str(private)],check=True)
    verify=args.verify is not None
    folder=args.verify.resolve() if verify else ROOT.parent/"runs"/"phase5"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.screen:
        folder=args.screen.resolve()
    if not verify and not args.screen:
        folder.mkdir(parents=True)
        prep=sp.run([sys.executable,"-B",str(ROOT/"evidence.py"),str(folder)])
        if prep.returncode:
            raise RuntimeError("Could not reproduce earlier phase evidence")
    print("Evidence:",folder,flush=True)
    tls=provision()
    for port in (17050,17051,17052,17053,17054,17055,17056,18051,18052,18054):
        with socket.socket() as sock:
            sock.bind((HOST,port))
    order_env=dict(BASE, ORDERER_GENERAL_LISTENADDRESS=HOST, ORDERER_GENERAL_LISTENPORT="17050",
        ORDERER_GENERAL_LOCALMSPID="OrdererMSP", ORDERER_GENERAL_LOCALMSPDIR=str(tls.parent/"msp"),
        ORDERER_GENERAL_BOOTSTRAPMETHOD="none",ORDERER_CHANNELPARTICIPATION_ENABLED="true",
        ORDERER_FILELEDGER_LOCATION=str(STATE/"orderer-ledger"),ORDERER_CONSENSUS_WALDIR=str(STATE/"wal"),
        ORDERER_CONSENSUS_SNAPDIR=str(STATE/"snap"),ORDERER_GENERAL_TLS_ENABLED="false",
        ORDERER_GENERAL_CLUSTER_LISTENADDRESS=HOST,ORDERER_GENERAL_CLUSTER_LISTENPORT="17055",
        ORDERER_GENERAL_CLUSTER_SERVERCERTIFICATE=str(tls/"server.crt"),
        ORDERER_GENERAL_CLUSTER_SERVERPRIVATEKEY=str(tls/"server.key"),
        ORDERER_GENERAL_CLUSTER_CLIENTCERTIFICATE=str(tls/"server.crt"),
        ORDERER_GENERAL_CLUSTER_CLIENTPRIVATEKEY=str(tls/"server.key"),
        ORDERER_ADMIN_LISTENADDRESS=f"{HOST}:17053",ORDERER_ADMIN_TLS_ENABLED="false",
        ORDERER_OPERATIONS_LISTENADDRESS=f"{HOST}:17056")
    start("orderer",[BIN/"orderer.exe"],order_env)
    ready(17053)
    admin=[BIN/"osnadmin.exe","channel"]
    flags=["-o",f"{HOST}:17053"]
    rc,out=run(admin+["list",*flags])
    if f'"{CHANNEL}"' not in out:
        run(admin+["join","--channelID",CHANNEL,"--config-block","channel.block",*flags])
    for i in (1,2):
        env=peer_env(i)
        start(f"peer{i}",[BIN/"peer.exe","node","start","--peer-chaincodedev=true"],env)
        ready(17051 if i==1 else 18051)
        admin_env=peer_env(i,True)
        if CHANNEL not in run([BIN/"peer.exe","channel","list"],admin_env)[1]:
            run([BIN/"peer.exe","channel","join","-b","channel.block"],admin_env)
    for attempt in range(25):
        rc,detail=run([BIN/"peer.exe","channel","fetch","newest","tip.block","-c",CHANNEL,"-o",ORDER],
                      peer_env(1,True), False)
        if rc == 0:
            break
        time.sleep(.5)
    else:
        raise RuntimeError(detail)
    name="screen" if args.screen else "audit"
    ccid=name+":1"
    definition=["--channelID",CHANNEL,"--name",name,"--version","1","--sequence","1",
                "--signature-policy","OR('Org1MSP.peer','Org2MSP.peer')"]
    for i in (1,2):
        ccenv=dict(BASE,CORE_CHAINCODE_ID_NAME=ccid,CORE_PEER_TLS_ENABLED="false")
        start(f"contract{i}",[shutil.which("node"),ROOT/"dist/contract.js","--peer.address",
                               f"{HOST}:{17052 if i==1 else 18052}"],ccenv)
    peer=[BIN/"peer.exe","lifecycle","chaincode"]
    rc,_=run(peer+["querycommitted","--channelID",CHANNEL,"--name",name],peer_env(1,True),False)
    if rc:
        for i in (1,2):
            rc,_ = run(peer+["queryapproved","--channelID",CHANNEL,"--name",name,"--sequence","1"],peer_env(i,True),False)
            if rc == 0:
                continue
            run(peer+["approveformyorg","-o",ORDER,*definition,"--package-id",ccid],peer_env(i,True))
        run(peer+["commit","-o",ORDER,*definition,"--peerAddresses",f"{HOST}:17051",
                  "--peerAddresses",f"{HOST}:18051"],peer_env(1,True))
    for _ in range(160):
        if all("REGISTERED" in log.read_text(errors="replace").upper() for p,log in PROCS[-2:]):
            break
        time.sleep(.25)
    ready(17051)
    if args.screen:
        sp.run([sys.executable,"-B",str(ROOT.parent/"phase6.py"),"--ledger-run",str(folder)],check=True)
        return
    rc,out=run([shutil.which("node"),ROOT/"dist/gateway.js",folder,*(["--verify"] if verify else [])],BASE)
    print(out)


if __name__=="__main__":
    try:
        network()
    finally:
        for p,_ in reversed(PROCS):
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=15)
