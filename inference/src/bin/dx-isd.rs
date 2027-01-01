//! dx-isd 单文件发布启动器入口：内嵌运行时并转交核心程序执行。

#[path = "../bundled.rs"]
mod bundled;

fn main() {
    bundled::run_single_binary();
}
