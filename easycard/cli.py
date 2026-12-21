"""Unified CLI entrypoint for EasyCardAI (`easycard daemon | control | list-surfaces | inspect | run`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from easycard.agents import create_agent
from easycard.platform import create_platform_adapter
from easycard.recorder import DEFAULT_TRAJECTORY_FILE, TrajectoryRecorder
from easycard.runner import HlddzAutomationRunner, RunnerConfig
from easycard.runner.live_daemon import LIVE_DIR, LiveBridgeDaemon, _atomic_write_json
from easycard.vision import HlddzUiDetector, YoloCardDetector


def _cmd_daemon(args: argparse.Namespace) -> int:
    daemon = LiveBridgeDaemon(platform_name=args.platform)
    return daemon.run()


def _cmd_control(args: argparse.Namespace) -> int:
    ctrl_path = Path(LIVE_DIR) / "control.json"
    data: dict[str, object] = {}
    if ctrl_path.is_file():
        try:
            data = json.loads(ctrl_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    if args.mode is not None:
        data["mode"] = args.mode
    if args.pacing is not None:
        data["pacing"] = args.pacing
    if args.yield_seconds is not None:
        data["human_yield_seconds"] = float(args.yield_seconds)
    if args.continuous is not None:
        data["continuous_games"] = args.continuous == "on"
    if args.bg_mode is not None:
        data["background_click_mode"] = args.bg_mode
    if args.reload:
        data["reload"] = True
    _atomic_write_json(ctrl_path, data)
    print(f"[热更新已写入] {ctrl_path}: {json.dumps(data, ensure_ascii=False)}")
    return 0


def _cmd_list_surfaces(args: argparse.Namespace) -> int:
    adapter = create_platform_adapter(args.platform)
    try:
        surfaces = adapter.list_surfaces()
        guessed = adapter.find_game_surface(query=args.window)
        if not surfaces:
            print(
                "[提示] 未枚举到窗口/设备。若在 macOS 上首次运行，请确认已在 "
                "『系统设置 -> 隐私与安全性 -> 屏幕录制』中勾选你的终端 (Warp / Terminal / iTerm)。"
            )
            return 1

        print(f"检测到 {len(surfaces)} 个可用窗口/设备 (平台: {adapter.platform_name}):")
        for s in surfaces:
            marker = "  <-- [自动匹配目标]" if (guessed and s.surface_id == guessed.surface_id) else ""
            print(f"  - {s.display_label}{marker}")
        return 0
    finally:
        adapter.close()


def _resolve_target_surface(adapter, surface_id: str | None, window_query: str | None):
    target = adapter.find_game_surface(surface_id=surface_id, query=window_query)
    if target is None:
        print(
            "[错误] 未找到匹配的《欢乐斗地主》窗口。\n"
            "  1. 请先运行 `.venv/bin/easycard list-surfaces` 查看窗口列表与 ID；\n"
            "  2. 确保游戏窗口未最小化，并通过 `--surface-id <ID>` 或 `--window <关键词>` 指定；\n"
            "  3. macOS 需授予当前终端『屏幕录制』与（全自动点击时）『辅助功能』权限。",
            file=sys.stderr,
        )
        sys.exit(2)
    return target


def _build_runner(args: argparse.Namespace, mode: str) -> tuple[HlddzAutomationRunner, object]:
    adapter = create_platform_adapter(args.platform)
    target = _resolve_target_surface(adapter, args.surface_id, args.window)
    card_detector = YoloCardDetector(conf_threshold=args.yolo_conf)
    ui_detector = HlddzUiDetector()
    agent = create_agent(args.agent, checkpoint_path=args.checkpoint, device=args.device)
    recorder = TrajectoryRecorder(output_jsonl=args.trajectory_out)
    cfg = RunnerConfig(
        mode=mode,
        poll_interval=args.interval,
        confirm_frames=args.confirm_frames,
        use_system_ocr=not args.no_ocr,
        human_yield_seconds=args.yield_seconds,
        pacing=args.pacing,
        continuous_games=not args.single_game,
    )
    runner = HlddzAutomationRunner(
        platform=adapter,
        card_detector=card_detector,
        ui_detector=ui_detector,
        agent=agent,
        recorder=recorder,
        config=cfg,
    )
    return runner, target


def _cmd_inspect(args: argparse.Namespace) -> int:
    runner, target = _build_runner(args, mode="assist")
    try:
        report = runner.inspect_once(target, out_image_path=args.out)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\n[完成] 已保存可视化标注截图至: {report['annotated_image']}")
        return 0
    finally:
        runner.platform.close()


def _cmd_run(args: argparse.Namespace) -> int:
    runner, target = _build_runner(args, mode=args.mode)
    try:
        runner.run_forever(target)
        return 0
    finally:
        runner.platform.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="easycard",
        description="EasyCardAI — 跨平台《欢乐斗地主》拟人微操视觉对弈、后台不抢鼠与实盘训练采集底座",
    )
    p.add_argument(
        "--platform",
        default="auto",
        choices=["auto", "macos", "android", "windows", "linux"],
        help="目标运行平台适配器 (默认: auto 自动识别当前系统)",
    )
    p.set_defaults(func=_cmd_daemon)
    sub = p.add_subparsers(dest="command")

    p_daemon = sub.add_parser("daemon", help="零配置一键启动全自动守护进程（拟人思考抖动+仅点游戏窗接管+代码热重载）")
    p_daemon.set_defaults(func=_cmd_daemon)

    p_ctrl = sub.add_parser("control", help="运行中实时热切换模式、拟人节奏或后台点击策略")
    p_ctrl.add_argument("--mode", choices=["auto", "assist", "pause", "stop"], default=None, help="切换运行模式")
    p_ctrl.add_argument("--pacing", choices=["fast", "natural", "cautious"], default=None, help="拟人思考与点击节奏档位")
    p_ctrl.add_argument("--yield-seconds", type=float, default=None, help="玩家点击游戏界面后自动避让秒数")
    p_ctrl.add_argument("--bg-mode", choices=["auto", "post_to_pid", "cursor"], default=None, help="后台点击投递策略")
    p_ctrl.add_argument("--continuous", choices=["on", "off"], default=None, help="是否自动开下一局")
    p_ctrl.add_argument("--reload", action="store_true", help="触发运行中的守护进程热重启")
    p_ctrl.set_defaults(func=_cmd_control)

    p_list = sub.add_parser("list-surfaces", help="列出当前系统所有可见窗口或连接的 Android 设备")
    p_list.add_argument("--window", default=None, help="可选窗口标题/进程名过滤词")
    p_list.set_defaults(func=_cmd_list_surfaces)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--surface-id", default=None, help="精确指定窗口 ID 或 ADB 设备序列号")
    common.add_argument("--window", default=None, help="按窗口标题或进程名模糊匹配 (如 '欢乐斗地主' 或 '腾讯应用宝')")
    common.add_argument("--agent", default="douzero_resnet", choices=["douzero_resnet", "tinylm"], help="决策模型")
    common.add_argument("--checkpoint", default=None, help="自研模型权重路径 (当 --agent=tinylm 时必填)")
    common.add_argument("--device", default="cpu", help="PyTorch 推理设备 (cpu / cuda / mps)")
    common.add_argument("--yolo-conf", type=float, default=0.54, help="YOLO 扑克牌检测置信度阈值")
    common.add_argument("--no-ocr", action="store_true", help="禁用系统原生 OCR")
    common.add_argument("--pacing", default="natural", choices=["fast", "natural", "cautious"], help="拟人思考与多点操作节奏")
    common.add_argument("--yield-seconds", type=float, default=5.0, help="玩家明确点击游戏窗口后让出控制权的秒数")
    common.add_argument("--interval", type=float, default=0.08, help="对局活跃态视觉轮询间隔秒数")
    common.add_argument("--confirm-frames", type=int, default=2, help="对手出牌稳定确认帧数")
    common.add_argument("--single-game", action="store_true", help="只打完一局即自动停止")
    common.add_argument(
        "--trajectory-out",
        default=str(DEFAULT_TRAJECTORY_FILE),
        help="实盘轨迹 JSONL 保存路径",
    )

    p_insp = sub.add_parser("inspect", parents=[common], help="单帧抓拍诊断")
    p_insp.add_argument("--out", default="runs/inspect_annotated.png", help="标注诊断图输出路径")
    p_insp.set_defaults(func=_cmd_inspect)

    p_run = sub.add_parser("run", parents=[common], help="启动实时辅助推荐 (assist) 或全自动拟人对弈 (auto)")
    p_run.add_argument("--mode", default="assist", choices=["assist", "auto"])
    p_run.set_defaults(func=_cmd_run)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", _cmd_daemon)
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
