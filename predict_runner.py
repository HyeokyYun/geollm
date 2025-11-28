import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

# 실행할 원본 파일 이름
TARGET_SCRIPT = "predict_kor.py"

# 공통으로 들어갈 인자들 (본인의 설정에 맞게 수정)
COMMON_ARGS = [
    "--ccode", "KOR_14",
    "--csv", "KOR_14_o4-mini_GRDP_paragraph_output_gt.csv",
    "--label_csv", "KOR_GRDP_2018_2021_1Billionwon.csv",
    "--target_var", "GRDP",
    "--model", "o4-mini",
    "--timeline", "2021"
]

def run_script(iter_idx):
    """
    특정 iter_idx를 인자로 넘겨서 스크립트를 실행하는 함수
    """
    cmd = [sys.executable, TARGET_SCRIPT] + COMMON_ARGS + ["--target_iter", str(iter_idx)]
    
    print(f"[Start] Launching Iteration {iter_idx}...")
    
    # 프로세스 실행 (capture_output=False로 해서 로그가 터미널에 바로 뜨게 함)
    # 로그가 섞이는게 싫으면 capture_output=True로 바꾸고 나중에 출력
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print(f"[Done] Iteration {iter_idx} finished successfully.")
    else:
        print(f"[Error] Iteration {iter_idx} failed with code {result.returncode}.")

# 동시에 실행할 이터레이션 개수 (0, 1, 2)
iterations = [0, 1, 2]

# ThreadPoolExecutor를 쓰지만 내부적으로 subprocess를 띄우므로 실제로는 멀티 프로세스 효과
print(f"Running {len(iterations)} jobs in parallel...")

with ThreadPoolExecutor(max_workers=len(iterations)) as executor:
    executor.map(run_script, iterations)

print("All jobs completed.")