"""Exercise actual scoped immutable Home deployment, with synthetic CLI/state only."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
HOME_REPO = "/home/laisky/repo/laisky/VPS"
IMAGE = "ppcelery/ramjet:1234567@sha256:" + "a" * 64
ROLLBACK = "ppcelery/ramjet@sha256:" + "b" * 64
STATE_OLD = "previous-image-id"
STATE_NEW = "release-image-id"
SETTINGS = {"synthetic": "dollar$value"}
FAKE = r"""#!/usr/bin/env python3
import json, os, sys, stat
from pathlib import Path
import yaml
args = sys.argv[1:]
name = Path(sys.argv[0]).name
calls = Path(os.environ['TEST_CALLS'])
state = Path(os.environ['TEST_STATE'])
mode = os.environ['TEST_MODE']
old, new = 'previous-image-id', 'release-image-id'
image, rollback = os.environ['TEST_IMAGE'], os.environ['TEST_ROLLBACK']
settings = os.environ['VPS_RESOLVED_RAMJET_PYTHON_SETTINGS_JSON']
with calls.open('a') as f: f.write(json.dumps([name, *args]) + '\n')
if name == 'docker-compose': raise SystemExit(127)
def target():
    return {'Name':'/vps-ramjet-1','Id':'ramjet-id','Image':state.read_text(),
      'State':{'Running':True,'StartedAt':'synthetic-start'},'RestartCount':0,
      'Config':{'Labels':{'com.docker.compose.project':'vps','com.docker.compose.service':'ramjet'},
        'Env':['RAMJET_SETTINGS_JSON='+settings,'EXISTING=value'], 'Cmd':['python','-m','ramjet']},
      'NetworkSettings':{'Networks':{'vps_default':{}}},
      'HostConfig':{'PortBindings':{'8000/tcp':[]},'RestartPolicy':{'Name':'unless-stopped'},'LogConfig':{'Type':'json-file'}},
      'Mounts':[{'Source':'/state','Destination':'/app/state','RW':True}]}
def sibling():
    return {'Name':'/vps-sibling-1','Id':'sibling-id','Image':'sibling-image',
      'State':{'StartedAt':'sibling-start'},'RestartCount':0}
if args == ['ps','-aq']: print('ramjet-id sibling-id'); raise SystemExit(0)
if args[:1] == ['inspect']:
    if args[1:] == ['vps-ramjet-1']: print(json.dumps([target()])); raise SystemExit(0)
    if args[1:] == ['ramjet-id','sibling-id']: print(json.dumps([target(),sibling()])); raise SystemExit(0)
if args[:2] == ['image','inspect']:
    ref=args[2]
    if ref in (old,rollback): print(json.dumps([{'Id':old,'RepoDigests':[rollback]}])); raise SystemExit(0)
    if ref==image: print(json.dumps([{'Id':new,'RepoDigests':[image]}])); raise SystemExit(0)
if args == ['exec','vps-ramjet-1','python','/app/scripts/check_container_health.py']:
    if state.read_text()==new:
        if mode=='health-fail': raise SystemExit(23)
        if mode=='health-retry':
            attempts=Path(str(state)+'-health');count=int(attempts.read_text()) if attempts.exists() else 0;attempts.write_text(str(count+1))
            if count==0: raise SystemExit(23)
    raise SystemExit(0)
assert args[:4]==['compose','-p','vps','--project-directory']
assert Path(args[4])==Path.cwd() and args[5:8]==['--env-file','/dev/null','-f']
config=Path(args[8]);assert stat.S_IMODE(config.stat().st_mode)==0o600
model=yaml.safe_load(config.read_text());assert set(model)=={'services'} and set(model['services'])=={'ramjet'}
service=model['services']['ramjet'];ref=service['image'];assert ref in (image,rollback)
assert service['env_file']==['./configs/home/ramjet-python/runtime.env']
ops=args[9:]
if ops==['config','--format','json']:
    print(json.dumps({'services':{'ramjet':{'environment':{'RAMJET_SETTINGS_JSON':settings.replace('$','$$'),'EXISTING':'value'}}},'networks':{'default':{'name':'vps_default'}}}));raise SystemExit(0)
if ops==['pull','ramjet']:
    assert ref==image
    raise SystemExit(17 if mode=='pull-fail' else 0)
if ops==['up','-d','--no-deps','--force-recreate','--pull','never','--no-build','ramjet']:
    if ref==image and mode=='compose-fail': raise SystemExit(19)
    state.write_text(new if ref==image else old);raise SystemExit(0)
raise SystemExit(64)
"""


def deployment_script():
    data = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    return data["jobs"]["deploy"]["steps"][0]["with"]["script"]


def run_deployment(
    tmp_path,
    mode,
    *,
    valid_image=True,
    valid_model=True,
    masked_image_output=False,
    valid_digest=True,
):
    commands = tmp_path / "bin"
    commands.mkdir()
    for name in ("docker", "docker-compose"):
        file = commands / name
        file.write_text(
            FAKE.replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1)
        )
        file.chmod(0o755)
    # A Python interpreter wrapper replaces only retry sleep, not the workflow.
    python = commands / "python3"
    python.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -c \'import sys,time; time.sleep=lambda _:None; sys.argv=sys.argv[1:]; exec(compile(sys.stdin.read(),"<deploy>","exec"))\' "$@"\n'
    )
    python.chmod(0o755)
    home_repo = tmp_path / HOME_REPO.lstrip("/")
    home_repo.mkdir(parents=True)
    (home_repo / "compose").mkdir()
    runtime = (
        "./configs/home/ramjet-python/runtime.env" if valid_model else "./unrelated.env"
    )
    (home_repo / "compose/home.yml").write_text(
        yaml.safe_dump(
            {
                "services": {
                    "ramjet": {
                        "image": "ppcelery/ramjet:latest",
                        "env_file": [runtime],
                        "volumes": ["/state:/app/state"],
                    },
                    "sibling": {"env_file": ["./unrelated.env"]},
                }
            }
        )
    )
    scripts = home_repo / "scripts"
    scripts.mkdir()
    wrapper = scripts / "vault-compose-env.py"
    wrapper.write_text('#!/bin/sh\nexec "$@"\n')
    wrapper.chmod(0o755)
    op = tmp_path / ".local/bin/op"
    op.parent.mkdir(parents=True)
    op.write_text(
        '#!/bin/sh\n[ "$1" = run ] && [ "$2" = --env-file=configs/home/ramjet-python/credentials.env ] && [ "$3" = -- ] || exit 62\n'
        'printf "%s\\n" "$2" >> "$TEST_VAULT_CALLS"\nshift 3\nexec "$@"\n'
    )
    op.chmod(0o755)
    state = tmp_path / "state"
    state.write_text(STATE_OLD)
    calls = tmp_path / "calls"
    script = deployment_script().replace(f"cd {HOME_REPO}", f'cd "{home_repo}"')
    script = (
        script.replace(
            "${{ needs.build_hash.outputs.image }}",
            (
                ""
                if masked_image_output
                else (
                    IMAGE.split("@", 1)[0] if valid_image else "ppcelery/ramjet:latest"
                )
            ),
        )
        .replace(
            "${{ needs.build_hash.outputs.digest }}",
            IMAGE.split("@", 1)[1] if valid_digest else "",
        )
        .replace("${{ github.sha }}", "1234567" + "a" * 33 if valid_image else "latest")
    )
    env = dict(
        os.environ,
        PATH=str(commands) + ":" + str(Path(sys.executable).parent) + ":/usr/bin:/bin",
        TEST_MODE=mode,
        TEST_STATE=str(state),
        TEST_CALLS=str(calls),
        TEST_VAULT_CALLS=str(tmp_path / "vault-calls"),
        TEST_IMAGE=IMAGE,
        TEST_ROLLBACK=ROLLBACK,
        HOME=str(tmp_path),
        VPS_RESOLVED_RAMJET_PYTHON_SETTINGS_JSON=json.dumps(SETTINGS),
    )
    result = subprocess.run(
        ["sh", "-c", script], env=env, text=True, capture_output=True, timeout=15
    )
    recorded = (
        [json.loads(line) for line in calls.read_text().splitlines()]
        if calls.exists()
        else []
    )
    assert (tmp_path / "vault-calls").read_text().splitlines() == [
        "--env-file=configs/home/ramjet-python/credentials.env"
    ]
    return result, state.read_text(), recorded


def compose_operations(calls):
    return [c[10:] for c in calls if c[:2] == ["docker", "compose"]]


def test_deploy_uses_existing_home_layout(tmp_path):
    result, state, calls = run_deployment(tmp_path, "healthy")
    assert result.returncode == 0, result.stderr
    assert state == STATE_NEW and len(compose_operations(calls)) == 3


def test_deploy_uses_available_compose_v2(tmp_path):
    result, state, calls = run_deployment(tmp_path, "healthy")
    assert result.returncode == 0, result.stderr
    assert state == STATE_NEW and all(c[0] == "docker" for c in calls)


def test_deploy_failed_pull_stops_before_recreation(tmp_path):
    result, state, calls = run_deployment(tmp_path, "pull-fail")
    assert result.returncode != 0 and state == STATE_OLD
    assert compose_operations(calls) == [
        ["config", "--format", "json"],
        ["pull", "ramjet"],
    ]


def test_deploy_recreate_failure_is_reported(tmp_path):
    result, state, calls = run_deployment(tmp_path, "compose-fail")
    assert result.returncode != 0 and state == STATE_OLD
    assert "prior runtime restored" in result.stderr
    assert len([c for c in compose_operations(calls) if c[0] == "up"]) == 2


def test_deploy_pulls_immutable_and_recreates_only_ramjet(tmp_path):
    result, state, calls = run_deployment(tmp_path, "healthy")
    assert result.returncode == 0, result.stderr
    assert state == STATE_NEW
    assert compose_operations(calls) == [
        ["config", "--format", "json"],
        ["pull", "ramjet"],
        [
            "up",
            "-d",
            "--no-deps",
            "--force-recreate",
            "--pull",
            "never",
            "--no-build",
            "ramjet",
        ],
    ]
    assert ["docker", "image", "inspect", IMAGE] in calls


def test_deploy_retries_health_until_accepted(tmp_path):
    result, state, calls = run_deployment(tmp_path, "health-retry")
    assert result.returncode == 0, result.stderr
    assert state == STATE_NEW
    assert len([c for c in calls if c[:2] == ["docker", "exec"]]) == 3


def test_deploy_exhausted_health_restores_exact_prior(tmp_path):
    result, state, calls = run_deployment(tmp_path, "health-fail")
    assert result.returncode != 0 and state == STATE_OLD
    assert "prior runtime restored" in result.stderr
    assert len([c for c in calls if c[:2] == ["docker", "exec"]]) == 32
    assert len([c for c in compose_operations(calls) if c[0] == "up"]) == 2
    assert ["docker", "image", "inspect", ROLLBACK] in calls


@pytest.mark.parametrize("valid_image,valid_model", [(False, True), (True, False)])
def test_deploy_refuses_unsafe_image_or_target_model(
    tmp_path, valid_image, valid_model
):
    result, state, calls = run_deployment(
        tmp_path, "healthy", valid_image=valid_image, valid_model=valid_model
    )
    assert result.returncode != 0 and state == STATE_OLD
    assert not compose_operations(calls)


def test_masked_build_image_output_does_not_block_exact_release(tmp_path):
    result, state, calls = run_deployment(tmp_path, "healthy", masked_image_output=True)
    assert result.returncode == 0, result.stderr
    assert state == STATE_NEW
    assert ["docker", "image", "inspect", IMAGE] in calls


def test_missing_build_digest_still_fails_before_recreation(tmp_path):
    result, state, calls = run_deployment(tmp_path, "healthy", valid_digest=False)
    assert result.returncode != 0
    assert "Invalid immutable Ramjet release image" in result.stderr
    assert state == STATE_OLD and not calls
