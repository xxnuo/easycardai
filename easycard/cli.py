"""Unified CLI entrypoint for EasyCardAI (`easycard daemon | list-surfaces | inspect | run`)."""

from __future__ import annotations

import argparse
import json
import sys

from easycard.agents import create_agent
from easycard.platform import create_platform_adapter
from easycard.recorder import DEFAULT_TRAJECTORY_FILE, TrajectoryRecorder
from easycard.runner import HlddzAutomationRunner, RunnerConfig
from easycard.runner.live_daemon import LiveBridgeDaemon
from easycard.vision import HlddzUiDetector, YoloCardDetector


def _cmd_daemon(args: argparse.Namespace) -> int:
    daemon = LiveBridgeDaemon(platform_name=args.platform)
    return daemon.run()


def _cmd_list_surfaces(args: argparse.Namespace) -> int:
    adapter = create_platform_adapter(args.platform)
    surfaces = adapter.list_surfaces()
    guessed = adapter.find_game_surface(query=args.window)
    if not surfaces:
        print(
            "[提示] 未枚举到窗口/设备。若在 macOS 上首次运行，请确认已在 "
            "『系统设置 -> 隐私与安全性 -> 屏幕录制』中勾选你的终端 (Terminal / iTerm / Cursor / VS Code)。"
        )
        return 1

    print(f"检测到 {len(surfaces)} 个可用窗口/设备 (平台: {adapter.platform_name}):")
    for s in surfaces:
        marker = "  <-- [自动匹配目标]" if (guessed and s.surface_id == guessed.surface_id) else ""
        print(f"  - {s.display_label}{marker}")
    return 0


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
        use_system_ocr=args.ocr,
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
    report = runner.inspect_once(target, out_image_path=args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n[完成] 已保存可视化标注截图至: {report['annotated_image']}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    runner, target = _build_runner(args, mode=args.mode)
    runner.run_forever(target)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="easycard",
        description="EasyCardAI — 跨平台《欢乐斗地主》视觉识别对弈与实盘训练数据采集底座",
    )
    p.add_argument(
        "--platform",
        default="auto",
        choices=["auto", "macos", "android", "windows", "linux"],
        help="目标运行平台适配器 (默认: auto 自动识别当前系统)",
    )
    p.set_defaults(func=_cmd_daemon)
    sub = p.add_subparsers(dest="command")

    p_daemon = sub.add_parser("daemon", help="零配置一键启动全自动守护进程（自动弹窗请求权限、自动寻窗、实时输出诊断画面并支持远程热控）")
    p_daemon.set_defaults(func=_cmd_daemon)

    p_list = sub.add_parser("list-surfaces", help="列出当前系统所有可见窗口或连接的 Android 设备")
    p_list.add_argument("--window", default=None, help="可选窗口标题/进程名过滤词")
    p_list.set_defaults(func=_cmd_list_surfaces)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--surface-id", default=None, help="精确指定窗口 ID 或 ADB 设备序列号")
    common.add_argument("--window", default=None, help="按窗口标题或进程名模糊匹配 (如 '欢乐斗地主' 或 'WeChat')")
    common.add_argument("--agent", default="douzero_resnet", choices=["douzero_resnet", "tinylm"], help="决策模型")
    common.add_argument("--checkpoint", default=None, help="自研模型权重路径 (当 --agent=tinylm 时必填)")
    common.add_argument("--device", default="cpu", help="PyTorch 推理设备 (cpu / cuda / mps)")
    common.add_argument("--yolo-conf", type=float, default=0.56, help="YOLO 扑克牌检测置信度阈值")
    common.add_argument("--ocr", action="store_true", help="同时启用系统原生 OCR (macOS Apple Vision) 辅助识别按钮")
    common.add_argument("--interval", type=float, default=0.25, help="视觉轮询间隔秒数")
    common.add_argument("--confirm-frames", type=int, default=2, help="出牌稳定确认所需连续一致帧数")
    common.add_argument("--single-game", action="store_true", help="只打完一局即自动停止")
    common.add_argument(
        "--trajectory-out",
        default=str(DEFAULT_TRAJECTORY_FILE),
        help="实盘轨迹 JSONL 保存路径 (用于后续自博弈+真人循环训练)",
    )

    p_insp = sub.add_parser("inspect", parents=[common], help="单帧抓拍诊断：识别当前窗口牌面与按钮并输出可视化标注图")
    p_insp.add_argument("--out", default="runs/inspect_annotated.png", help="标注诊断图输出路径")
    p_insp.set_defaults(func=_cmd_inspect)

    p_run = sub.add_parser("run", parents=[common], help="启动实时辅助推荐 (assist) 或全自动打牌对弈 (auto)")
    p_run.add_argument(
        "--mode",
        default="assist",
        choices=["assist", "auto"],
        help="assist=只看牌推荐并采集真人牌谱(不点鼠标); auto=全自动叫牌加倍点牌对弈并采集牌谱",
    )
    p_run.set_defaults(func=_cmd_run)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", _cmd_daemon)
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
