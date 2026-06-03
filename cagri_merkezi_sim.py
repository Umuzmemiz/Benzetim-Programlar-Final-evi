

import simpy
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict
from typing import Dict, List, Tuple


C_P1   = "#E24B4A"   
C_P2   = "#EF9F27"   
C_P3   = "#1D9E75"   
C_BLUE = "#1F4E79"


RANDOM_SEED   = 42
ARRIVAL_RATE  = 2.0          
SERVICE_MEAN  = {1: 5, 2: 8, 3: 12}   
PRIORITY_DIST = {1: 0.20, 2: 0.50, 3: 0.30}
SIM_TIME      = 480          
N_REPLICATIONS = 30          

SCENARIOS = [
    {"label": "Senaryo 1\n3 Ajan", "agents": 3, "arrival": ARRIVAL_RATE},
    {"label": "Senaryo 2\n5 Ajan", "agents": 5, "arrival": ARRIVAL_RATE},
    {"label": "Senaryo 3\n8 Ajan", "agents": 8, "arrival": ARRIVAL_RATE},
    {"label": "Senaryo 4\nYoğun (5 Ajan)", "agents": 5, "arrival": ARRIVAL_RATE / 2},
]

PRIORITY_LABELS = {1: "Acil (P1)", 2: "Normal (P2)", 3: "Düşük (P3)"}
PRIORITY_COLORS = {1: C_P1, 2: C_P2, 3: C_P3}


def get_priority() -> int:
    r = random.random()
    if r < PRIORITY_DIST[1]:
        return 1
    elif r < PRIORITY_DIST[1] + PRIORITY_DIST[2]:
        return 2
    return 3


def run_simulation(num_agents: int, arrival_rate: float, seed: int) -> Dict:
    random.seed(seed)
    env    = simpy.Environment()
    agents = simpy.PriorityResource(env, capacity=num_agents)

    wait_times:    Dict[int, List[float]] = defaultdict(list)
    service_times: Dict[int, List[float]] = defaultdict(list)
    queue_log:     List[Tuple[float, int]] = []   
    busy_log:      List[Tuple[float, int]] = []   

    def call_process(call_id: int, priority: int):
        arrival = env.now
        queue_log.append((env.now, len(agents.queue)))

        with agents.request(priority=priority) as req:
            yield req
            wait = env.now - arrival
            wait_times[priority].append(wait)
            busy_log.append((env.now, agents.count))

            svc = random.expovariate(1 / SERVICE_MEAN[priority])
            service_times[priority].append(svc)
            yield env.timeout(svc)

            queue_log.append((env.now, len(agents.queue)))
            busy_log.append((env.now, agents.count))

    def call_generator():
        cid = 0
        while True:
            yield env.timeout(random.expovariate(1 / arrival_rate))
            priority = get_priority()
            cid += 1
            env.process(call_process(cid, priority))

    env.process(call_generator())
    env.run(until=SIM_TIME)

    
    all_waits = []
    stats_by_priority = {}
    for p in [1, 2, 3]:
        wt = wait_times[p]
        st = service_times[p]
        all_waits.extend(wt)
        stats_by_priority[p] = {
            "count":       len(wt),
            "avg_wait":    np.mean(wt)    if wt else 0,
            "max_wait":    np.max(wt)     if wt else 0,
            "p90_wait":    np.percentile(wt, 90) if wt else 0,
            "avg_service": np.mean(st)    if st else 0,
        }

    total_calls = sum(len(wait_times[p]) for p in [1, 2, 3])
    total_work  = sum(
        sum(service_times[p]) for p in [1, 2, 3]
    )
    utilization = total_work / (num_agents * SIM_TIME) if SIM_TIME > 0 else 0

    return {
        "stats":       stats_by_priority,
        "overall_avg": np.mean(all_waits) if all_waits else 0,
        "overall_max": np.max(all_waits)  if all_waits else 0,
        "total_calls": total_calls,
        "utilization": min(utilization, 1.0),
        "queue_log":   queue_log,
        "busy_log":    busy_log,
        "wait_raw":    dict(wait_times),
    }

def run_monte_carlo(num_agents: int, arrival_rate: float,
                    n: int = N_REPLICATIONS) -> Dict:
    avg_waits, utils, total_calls = [], [], []
    for i in range(n):
        r = run_simulation(num_agents, arrival_rate, seed=i * 17 + 3)
        avg_waits.append(r["overall_avg"])
        utils.append(r["utilization"])
        total_calls.append(r["total_calls"])

    ci95 = 1.96 * np.std(avg_waits) / np.sqrt(n)
    return {
        "mean_wait": np.mean(avg_waits),
        "ci":        ci95,
        "mean_util": np.mean(utils),
        "mean_calls": np.mean(total_calls),
    }

def plot_results(scenario_results: List[Dict], scenario_labels: List[str]):
    fig = plt.figure(figsize=(16, 20))
    fig.patch.set_facecolor("#FAFAFA")
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.50, wspace=0.35)


    ax1 = fig.add_subplot(gs[0, 0])
    r2  = scenario_results[1]   # 5 ajan
    data   = [r2["wait_raw"].get(p, []) for p in [1, 2, 3]]
    labels = ["Acil (P1)", "Normal (P2)", "Düşük (P3)"]
    bp = ax1.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], [C_P1, C_P2, C_P3]):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    for median in bp["medians"]:
        median.set_color("black"); median.set_linewidth(2)
    ax1.set_title("Önceliğe Göre Bekleme Süresi Dağılımı\n(5 Ajan, Senaryo 2)", fontsize=11, fontweight="bold", color=C_BLUE)
    ax1.set_ylabel("Bekleme Süresi (dk)")
    ax1.set_facecolor("#F7F9FC")
    ax1.grid(axis="y", alpha=0.4)


    ax2 = fig.add_subplot(gs[0, 1])
    avg_w = [r["overall_avg"] for r in scenario_results]
    colors = ["#E24B4A", "#1D9E75", "#2E75B6", "#EF9F27"]
    bars = ax2.bar(range(len(scenario_labels)), avg_w, color=colors, alpha=0.8, width=0.55)
    for bar, val in zip(bars, avg_w):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                 f"{val:.1f} dk", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(range(len(scenario_labels)))
    ax2.set_xticklabels([s.replace("\n", "\n") for s in scenario_labels], fontsize=8)
    ax2.set_ylabel("Ort. Bekleme Süresi (dk)")
    ax2.set_title("Senaryolara Göre Ortalama Bekleme Süresi", fontsize=11, fontweight="bold", color=C_BLUE)
    ax2.set_facecolor("#F7F9FC")
    ax2.grid(axis="y", alpha=0.4)


    ax3 = fig.add_subplot(gs[1, 0])
    x    = np.arange(len(scenario_labels))
    w    = 0.25
    for i, p in enumerate([1, 2, 3]):
        vals = [r["stats"].get(p, {}).get("avg_wait", 0) for r in scenario_results]
        ax3.bar(x + i*w, vals, width=w, label=PRIORITY_LABELS[p],
                color=PRIORITY_COLORS[p], alpha=0.8)
    ax3.set_xticks(x + w)
    ax3.set_xticklabels([s.replace("\n", "\n") for s in scenario_labels], fontsize=8)
    ax3.set_ylabel("Ort. Bekleme Süresi (dk)")
    ax3.set_title("Öncelik Sınıflarına Göre Bekleme\n(Senaryo Karşılaştırması)", fontsize=11, fontweight="bold", color=C_BLUE)
    ax3.legend(fontsize=9)
    ax3.set_facecolor("#F7F9FC")
    ax3.grid(axis="y", alpha=0.4)


    ax4 = fig.add_subplot(gs[1, 1])
    utils = [r["utilization"] * 100 for r in scenario_results]
    bars4 = ax4.bar(range(len(scenario_labels)), utils, color=colors, alpha=0.8, width=0.55)
    ax4.axhline(y=80, color="red", linestyle="--", linewidth=1.5, label="Kritik Eşik (%80)")
    ax4.axhline(y=50, color="orange", linestyle="--", linewidth=1.5, label="Optimal Bölge Alt (%50)")
    for bar, val in zip(bars4, utils):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"%{val:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax4.set_xticks(range(len(scenario_labels)))
    ax4.set_xticklabels([s.replace("\n", "\n") for s in scenario_labels], fontsize=8)
    ax4.set_ylabel("Kullanım Oranı (%)")
    ax4.set_ylim(0, 105)
    ax4.set_title("Sunucu Kullanım Oranı (ρ)", fontsize=11, fontweight="bold", color=C_BLUE)
    ax4.legend(fontsize=8)
    ax4.set_facecolor("#F7F9FC")
    ax4.grid(axis="y", alpha=0.4)

    
    ax5 = fig.add_subplot(gs[2, :])
    for i, (r, sc) in enumerate(zip(scenario_results, scenario_labels)):
        ql = r["queue_log"]
        if ql:
            times, lengths = zip(*ql)
            step = max(1, len(times) // 200)
            ax5.plot(times[::step], lengths[::step],
                     color=colors[i], alpha=0.8, linewidth=1.2,
                     label=sc.replace("\n", " — "))
    ax5.set_xlabel("Zaman (dk)")
    ax5.set_ylabel("Kuyruktaki Çağrı Sayısı")
    ax5.set_title("Kuyruk Uzunluğu Zaman Serisi (Tüm Senaryolar)", fontsize=11, fontweight="bold", color=C_BLUE)
    ax5.legend(fontsize=9, loc="upper right")
    ax5.set_facecolor("#F7F9FC")
    ax5.grid(alpha=0.4)


    ax6 = fig.add_subplot(gs[3, :])
    mc_results = []
    for sc in SCENARIOS:
        mc = run_monte_carlo(sc["agents"], sc["arrival"])
        mc_results.append(mc)

    means = [m["mean_wait"] for m in mc_results]
    cis   = [m["ci"]        for m in mc_results]
    x6    = np.arange(len(scenario_labels))
    ax6.bar(x6, means, yerr=cis, color=colors, alpha=0.8, width=0.5,
            capsize=6, error_kw={"elinewidth": 2, "ecolor": "#333333"})
    for xi, (m, ci) in enumerate(zip(means, cis)):
        ax6.text(xi, m + ci + 0.2, f"{m:.1f}±{ci:.1f}", ha="center",
                 va="bottom", fontsize=9, fontweight="bold")
    ax6.set_xticks(x6)
    ax6.set_xticklabels([s.replace("\n", "\n") for s in scenario_labels], fontsize=9)
    ax6.set_ylabel("Ort. Bekleme Süresi (dk)")
    ax6.set_title(f"Monte Carlo Simülasyonu — Ortalama Bekleme Süresi\n(n={N_REPLICATIONS} tekrar, %95 Güven Aralığı)", fontsize=11, fontweight="bold", color=C_BLUE)
    ax6.set_facecolor("#F7F9FC")
    ax6.grid(axis="y", alpha=0.4)

    
    fig.suptitle("Çağrı Merkezi Kuyruk Analizi — SimPy Simülasyon Sonuçları",
                 fontsize=15, fontweight="bold", color=C_BLUE, y=0.995)

    plt.savefig("C:/Users/umitm/Downloads/grafik_sonuclari.png", dpi=150,
                bbox_inches="tight", facecolor="#FAFAFA")
    print("[✓] Grafik kaydedildi: grafik_sonuclari.png")


def print_report(scenario_results, scenario_labels):
    print("\n" + "="*65)
    print(f"{'ÇAĞRI MERKEZİ SİMÜLASYON RAPORU':^65}")
    print("="*65)

    for r, label in zip(scenario_results, scenario_labels):
        print(f"\n{'─'*65}")
        print(f"  {label.replace(chr(10), ' | ')}")
        print(f"{'─'*65}")
        print(f"  {'Öncelik':<18} {'Çağrı':>7} {'Ort.Bek':>10} {'Maks.Bek':>10} {'P90.Bek':>10}")
        print(f"  {'-'*57}")
        for p in [1, 2, 3]:
            s = r["stats"].get(p, {})
            print(f"  {PRIORITY_LABELS[p]:<18} "
                  f"{s.get('count',0):>7} "
                  f"{s.get('avg_wait',0):>9.2f}dk "
                  f"{s.get('max_wait',0):>9.2f}dk "
                  f"{s.get('p90_wait',0):>9.2f}dk")
        print(f"  {'─'*57}")
        print(f"  {'Genel Ort. Bekleme:':<30} {r['overall_avg']:>6.2f} dk")
        print(f"  {'Toplam Çağrı:':<30} {r['total_calls']:>6}")
        print(f"  {'Sunucu Kullanım Oranı (ρ):':<30} {r['utilization']*100:>5.1f}%")

    print("\n" + "="*65)
    print(f"{'MONTE CARLO ANALİZİ (n='+str(N_REPLICATIONS)+' tekrar)':^65}")
    print("="*65)
    print(f"  {'Senaryo':<28} {'Ort.Bekleme':>12} {'%95 GA':>10} {'Util':>8}")
    print(f"  {'─'*60}")
    for sc in SCENARIOS:
        mc = run_monte_carlo(sc["agents"], sc["arrival"])
        lbl = sc["label"].replace("\n", " | ")
        print(f"  {lbl:<28} {mc['mean_wait']:>10.2f}dk "
              f"±{mc['ci']:>6.2f}dk "
              f"{mc['mean_util']*100:>7.1f}%")
    print("="*65)


if __name__ == "__main__":
    print("Simülasyon çalıştırılıyor...")

    scenario_results = []
    scenario_labels  = []

    for sc in SCENARIOS:
        r = run_simulation(sc["agents"], sc["arrival"], seed=RANDOM_SEED)
        scenario_results.append(r)
        scenario_labels.append(sc["label"])
        print(f"  [✓] {sc['label'].replace(chr(10), ' | ')} tamamlandı "
              f"→ ort. bekleme: {r['overall_avg']:.2f} dk, "
              f"ρ: {r['utilization']*100:.1f}%")

    print_report(scenario_results, scenario_labels)
    print("\nGrafikler oluşturuluyor...")
    plot_results(scenario_results, scenario_labels)
    print("\n[✓] Tüm işlemler tamamlandı.")
