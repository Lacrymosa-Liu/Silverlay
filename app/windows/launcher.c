/* Silverlay portable Win64 launcher. No setup, shell, elevation or registry writes. */
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shobjidl.h>
#include <strsafe.h>

#define PATH_CAPACITY 32768
#define COMMAND_CAPACITY 32767

static WCHAR folder[PATH_CAPACITY];
static WCHAR interpreter[PATH_CAPACITY];
static WCHAR script[PATH_CAPACITY];
static WCHAR command[COMMAND_CAPACITY];

static int problem(const WCHAR *reason, DWORD code) {
    WCHAR text[640];
    StringCchPrintfW(text, ARRAYSIZE(text),
        L"%ls\n\n请把 Silverlay 解压到本地可写目录。首次使用先运行 Install.cmd，"
        L"安装后保留 app 和 runtime 文件夹。\n"
        L"需要进一步检查时，请双击同一目录的 Diagnose.cmd。\n\n"
        L"错误代码 0x%08lX", reason, code);
    MessageBoxW(NULL, text, L"Silverlay", MB_OK | MB_ICONERROR | MB_SETFOREGROUND);
    return (int)(code ? code : ERROR_GEN_FAILURE);
}

static BOOL is_file(const WCHAR *path) {
    DWORD attributes = GetFileAttributesW(path);
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, LPWSTR args, int show) {
    (void)instance;
    (void)previous;
    (void)show;
    SetCurrentProcessExplicitAppUserModelID(L"Silverlay.Studio.0");

    DWORD length = GetModuleFileNameW(NULL, folder, ARRAYSIZE(folder));
    if (!length || length >= ARRAYSIZE(folder)) {
        return problem(L"无法定位启动程序所在的目录。", GetLastError());
    }
    WCHAR *end = wcsrchr(folder, L'\\');
    if (!end) {
        return problem(L"启动程序路径无效。", ERROR_BAD_PATHNAME);
    }
    *end = L'\0';
    if (FAILED(StringCchPrintfW(interpreter, ARRAYSIZE(interpreter),
                                L"%ls\\runtime\\pythonw.exe", folder)) ||
        FAILED(StringCchPrintfW(script, ARRAYSIZE(script),
                                L"%ls\\app\\main.py", folder))) {
        return problem(L"软件路径过长。", ERROR_FILENAME_EXCED_RANGE);
    }
    if (!is_file(interpreter)) {
        return problem(L"找不到 runtime\\pythonw.exe。", ERROR_FILE_NOT_FOUND);
    }
    if (!is_file(script)) {
        return problem(L"找不到 app\\main.py。", ERROR_FILE_NOT_FOUND);
    }
    /* Keep the caller's raw UTF-16 argument tail, including quoting and
       trailing backslashes. The absolute executable is passed separately to
       CreateProcessW. No command processor interprets the file names.
       Inherit the working directory so relative photo paths still resolve. */
    if (FAILED(StringCchPrintfW(command, ARRAYSIZE(command),
                               L"\"%ls\" -I -B -X utf8 \"%ls\" %ls",
                               interpreter, script, args ? args : L""))) {
        return problem(L"文件列表过长，请分批导入。", ERROR_FILENAME_EXCED_RANGE);
    }
    STARTUPINFOW start = {0};
    PROCESS_INFORMATION process = {0};
    start.cb = sizeof(start);
    if (!CreateProcessW(interpreter, command, NULL, NULL, FALSE, 0,
                        NULL, NULL, &start, &process)) {
        return problem(L"无法启动便携运行时。", GetLastError());
    }
    CloseHandle(process.hThread);
    DWORD status = 0;
    if (WaitForSingleObject(process.hProcess, INFINITE) != WAIT_OBJECT_0 ||
        !GetExitCodeProcess(process.hProcess, &status)) {
        DWORD error = GetLastError();
        CloseHandle(process.hProcess);
        return problem(L"无法读取程序退出状态。", error);
    }
    CloseHandle(process.hProcess);
    if (status != 0) {
        return problem(L"Silverlay 未能正常运行或退出。", status);
    }
    return 0;
}
