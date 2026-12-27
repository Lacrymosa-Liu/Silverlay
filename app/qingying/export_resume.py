"""Local delivery receipts for the Qt export queue.

SQLite is kept in the application data directory, never in the delivery
directory. Rows contain digest keys, slot numbers and verified output hashes.
No source paths, faces, strokes or recipe contents are serialized here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from types import SimpleNamespace
import uuid

from . import __version__, batch, catalog, engine, lut_source, recipe


def _digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",":"),
                      allow_nan=False).encode("utf-8")
    return sha256(data).hexdigest()


def _identity(path):
    return _digest(os.path.normcase(os.path.abspath(os.fspath(path))))


def recovered_session(work_folder, target):
    """Only backups created by this installation carry a session identifier."""
    try:
        source = Path(target)
        recovery = Path(work_folder)/"Recovery"
        if (not source.is_symlink() and not recovery.is_symlink() and source.is_file()
                and source.parent.resolve()==recovery.resolve()
                and re.fullmatch(r"[0-9a-f]{32}\.qystudio",source.name)
                and uuid.UUID(source.stem).version==4):
            return source.stem
    except OSError:
        pass
    return None


@dataclass(frozen=True)
class Scope:
    folder: Path
    project: str
    session: str
    inherited: str = ""

    @classmethod
    def current(cls, owner):
        project = _identity(owner.project_path) if owner.project_path else ""
        return cls(owner.work_folder/"Delivery",project,_digest(owner.work_id),_digest(owner._delivery_session))

    @property
    def database(self):
        return self.folder/"receipts-v1.sqlite3"

    def includes(self,project,session):
        return self.project==project if self.project else session in {self.session,self.inherited or self.session}


@dataclass
class Ticket:
    identifier: str
    output: batch.Output
    anonymous: bool
    numbers: dict[str,int]
    finished: int
    timestamp: int

    def same_settings(self,output,anonymous):
        return self.anonymous==anonymous and replace(self.output,collision=output.collision)==output

    def selected(self,paths):
        return [p for p in paths if _identity(p) in self.numbers]

    def number_for(self,path):
        return self.numbers[_identity(path)]

    def align(self,items):
        """Preserve prior numbering. Never add previous photos to a new selection."""
        result = []
        for item in items:
            number = self.numbers.get(_identity(item.path))
            if number is None:
                raise ValueError("本次选区包含原交付记录以外的照片，请更改范围或新建导出")
            result.append(replace(item,number=number))
        return result


def _connect(scope):
    if scope.folder.is_symlink() or scope.database.is_symlink():
        raise OSError("本地交付记录不能通过符号链接写入")
    scope.folder.mkdir(exist_ok=True,parents=True)
    db = sqlite3.connect(scope.database,timeout=3.)
    try:
        db.executescript("""
            PRAGMA synchronous=FULL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, project TEXT NOT NULL, session TEXT NOT NULL,
                updated INTEGER NOT NULL, settings TEXT NOT NULL, anonymous INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS plan (
                run TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                source TEXT NOT NULL, number INTEGER NOT NULL, finished INTEGER NOT NULL,
                PRIMARY KEY(run,source), UNIQUE(run,number)
            );
            CREATE TABLE IF NOT EXISTS proofs (
                run TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                source TEXT NOT NULL, render TEXT NOT NULL, slot INTEGER NOT NULL,
                image TEXT NOT NULL, edit TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                PRIMARY KEY(run,source,render)
            );
        """)
        return db
    except Exception:
        db.close()
        raise


def _settings(payload, anonymous):
    data = json.loads(payload)
    if not isinstance(data,dict):
        raise ValueError("交付设置无效")
    options = batch.Output(**data).validate()
    if anonymous and (options.sidecar or options.template!="{num}"):
        raise ValueError("匿名序号不能使用原名或导出配方")
    return options


def attach_saved_project(scope):
    """Make this unsaved shoot's receipts reachable after its first Save.

    Never move an existing project's history to a new Save As destination.
    """
    if not scope.project or not scope.database.is_file():
        return
    db = _connect(scope)
    try:
        with db:
            db.execute("UPDATE runs SET project=? WHERE project='' AND session IN (?,?)",
                       (scope.project,scope.session,scope.inherited or scope.session))
    finally:
        db.close()


def recent(scope,paths,limit=5):
    """Read only. A new project never inherits an old delivery destination."""
    if (not scope.database.is_file() or scope.database.is_symlink()
            or scope.folder.is_symlink()):
        return []
    db = sqlite3.connect(scope.database.resolve().as_uri()+"?mode=ro",uri=True,timeout=.15)
    try:
        where,keys = (("project=?",(scope.project,)) if scope.project else
                      ("session IN (?,?)",(scope.session,scope.inherited or scope.session)))
        rows = db.execute(f"SELECT id,updated,settings,anonymous FROM runs WHERE {where} "
                          "ORDER BY updated DESC,rowid DESC LIMIT 12",keys).fetchall()
        if not rows:
            return []
        current = {_identity(path) for path in paths}
        result = []
        for run,stamp,settings,anonymous in rows:
            try:
                if not re.fullmatch("[0-9a-f]{32}",run) or anonymous not in (0,1):
                    continue
                options = _settings(settings,anonymous)
                plan = db.execute("SELECT source,number,finished FROM plan WHERE run=?",(run,)).fetchall()
                numbers = {key:n for key,n,_ in plan}
                if not current.intersection(numbers) or any(type(n) is not int or n<1 for n in numbers.values()):
                    continue
                if not (0<=stamp<4102444800):
                    continue
                result.append(Ticket(run,options,bool(anonymous),numbers,sum(bool(v) for _,_,v in plan),stamp))
            except (TypeError,ValueError,OverflowError,RecursionError):
                continue
            if len(result)>=limit:
                break
        return result
    finally:
        db.close()


def _lease(scope,identifier):
    from PySide6.QtCore import QLockFile
    if not re.fullmatch("[0-9a-f]{32}",identifier):
        raise ValueError("本地记录编号无效")
    lock = QLockFile(str(scope.folder/(identifier+".lock")))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise OSError("此交付记录正被另一个窗口使用，或本机记录目录不可写")
    return lock


def forget(scope,identifier):
    """Remove just one local receipt set. Never open an output for writing."""
    db = _connect(scope)
    lock = None
    try:
        lock = _lease(scope,identifier)
        with db:
            row = db.execute("SELECT project,session FROM runs WHERE id=?",(identifier,)).fetchone()
            if row and scope.includes(*row):
                db.execute("DELETE FROM runs WHERE id=?",(identifier,))
    finally:
        db.close()
        if lock is not None:
            lock.unlock()


def _cancelled(cancel):
    if cancel():
        raise engine.RenderCancelled("已停止交付")


def _fingerprint(path,cancel):
    """Read in short blocks so verifying a large TIFF remains cancellable."""
    path = Path(path)
    initial = path.stat()
    if path.is_symlink() or not path.is_file():
        raise ValueError("请使用普通文件")
    h = sha256()
    with path.open("rb") as source:
        while True:
            _cancelled(cancel)
            block = source.read(1024*1024)
            if not block:
                break
            h.update(block)
    final = path.stat()
    if ((initial.st_size,initial.st_mtime_ns,initial.st_ino) !=
            (final.st_size,final.st_mtime_ns,final.st_ino)):
        raise OSError("文件在校验期间被修改")
    return h.hexdigest()


def _settings_key(item, options, lut):
    params = item.params
    # An older receipt for an active LUT could describe the right bytes but
    # stale pixels decoded by a path/size/mtime cache. Rebuild only those.
    lut_key = ("snapshot",lut.digest) if lut is not None else ""
    # An automatically detected face on an otherwise untouched photo has no
    # effect on a bare raster. With a sidecar the face itself is part of the deliverable.
    state = item.state
    if not options.sidecar and not catalog.has_edits((params,state)):
        state = {}
    output = asdict(options)
    output.pop("collision")
    if output["depth"] is None:
        output["depth"] = 16 if options.ext in engine.TIFF_EXTENSIONS else 8
    output["directory"] = _identity(Path(options.directory).resolve())
    output["template"] = options.filename(item)
    if options.ext not in (".jpg",".jpeg"):
        output.pop("quality")
    date = Path(item.path).stat().st_mtime_ns if params.get("film_date") else None
    return _digest((1,__version__,params,state,lut_key,date,output))


def _verify_lut(item,lut,cancel):
    if lut is not None and lut_source.fingerprint(item.params,cancel=cancel)!=lut.digest:
        raise ValueError("调色文件在处理期间发生变化，已停止交付，请确认 LUT 后重试")


def _without_receipt(item,operation,cancel):
    """Storage trouble must not disable the colour check before publication."""
    lut = lut_source.for_render(item.params,cancel=cancel)
    if lut is None:
        return operation(item,cancel=cancel)
    with lut_source.use(lut):
        return operation(item,cancel=cancel,before_publish=lambda *_:_verify_lut(item,lut,cancel))


def _paths(item,options,slot):
    # Derive from the confirmed destination and current template. The database
    # cannot supply an arbitrary file to read, rename, replace or remove.
    if type(slot) is not int or not 0<=slot<10000:
        raise ValueError("交付记录编号无效")
    dest = Path(options.directory)/options.filename(item)
    if slot:
        dest = dest.with_name(f"{dest.stem}_{slot+1:02d}{dest.suffix}")
    return dest,dest.with_name(dest.name+".qingying.json") if options.sidecar else None


def _slot(item,options,filename):
    path = Path(filename)
    first,_ = _paths(item,options,0)
    if path.parent.resolve()!=first.parent.resolve():
        raise ValueError("成片目录发生变化")
    if path.name==first.name:
        return 0
    match = re.fullmatch(re.escape(first.stem)+r"_(\d{2,5})"+re.escape(first.suffix),path.name)
    if not match:
        raise ValueError("无法确认成片路径")
    slot = int(match[1])-1
    if path.name != _paths(item,options,slot)[0].name:
        raise ValueError("交付路径与本次设置不一致")
    return slot


class Delivery:
    """One worker-owned connection. Persist each completed item before progress."""
    def __init__(self,scope,options,items,*,ticket=None,anonymous=False,retry=False):
        self.scope = scope
        self.options = options.validate()
        self.anonymous = bool(anonymous)
        if self.anonymous and (options.template!="{num}" or options.sidecar):
            raise ValueError("匿名序号不能使用原名或导出配方")
        self.resume = ticket is not None
        self.retry = retry
        self.items = ticket.align(items) if ticket and not retry else list(items)
        # A different physical destination or encoding is its own plan. Do
        # not advertise prior completion totals as results for new settings.
        self.previous = ticket.identifier if ticket else None
        self.new = not ticket or not ticket.same_settings(options,self.anonymous)
        self.identifier = uuid.uuid4().hex if self.new else self.previous
        self.warning = ""
        self.db = None
        self.ticket = None
        self.lock = None

    def _begin(self):
        self.db = db = _connect(self.scope)
        self.lock = _lease(self.scope,self.identifier)
        output = json.dumps(asdict(self.options),ensure_ascii=False,allow_nan=False)
        stamp = int(time.time())
        with db:
            db.execute("BEGIN IMMEDIATE")
            if self.resume:
                info = db.execute("SELECT project,session FROM runs WHERE id=?",(self.previous,)).fetchone()
                if not info or not self.scope.includes(*info):
                    raise ValueError("找不到本项目对应的交付记录")
            if not self.new:
                db.execute("UPDATE runs SET settings=?,anonymous=?,updated=?,session=? WHERE id=?",
                           (output,self.anonymous,stamp,self.scope.session,self.identifier))
            else:
                db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?)",
                           (self.identifier,self.scope.project,self.scope.session,stamp,output,self.anonymous))
            for item in self.items:
                token = _identity(item.path)
                if self.retry:
                    # A validated in-session source relink keeps its number.
                    db.execute("DELETE FROM plan WHERE run=? AND number=? AND source<>? AND finished=0",
                               (self.identifier,item.number,token))
                db.execute("INSERT OR IGNORE INTO plan VALUES(?,?,?,0)",
                           (self.identifier,token,item.number))
                if self.resume:
                    actual = db.execute("SELECT number FROM plan WHERE run=? AND source=?",
                                        (self.identifier,token)).fetchone()
                    if not actual or actual[0]!=item.number:
                        raise ValueError("交付范围或编号已在另一窗口变化，请重新打开导出")
                    db.execute("UPDATE plan SET finished=0 WHERE run=? AND source=?",
                               (self.identifier,token))
        # Retry uses original item numbers and does not need to reload the UI.
        self.ticket = Ticket(self.identifier,self.options,self.anonymous,{},0,stamp)

    def _proof(self,token,key):
        if self.new:
            return None
        return self.db.execute(
            "SELECT slot,image,edit,width,height FROM proofs WHERE run=? AND source=? AND render=?",
            (self.identifier,token,key)).fetchone()

    def _write(self,token,key,slot,image="",edit="",size=(0,0),finished=False):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO proofs VALUES(?,?,?,?,?,?,?,?)",
                            (self.identifier,token,key,slot,image,edit,*size))
            self.db.execute("UPDATE plan SET finished=? WHERE run=? AND source=?",
                            (int(finished),self.identifier,token))

    def _verified(self,item,source_hash,token,key,proof,cancel,lut):
        slot,recorded,recipe_hash,width,height = proof
        photo,side = _paths(item,self.options,slot)
        if not photo.is_file() or photo.is_symlink():
            return None
        digest = _fingerprint(photo,cancel)
        if not recorded or digest!=recorded:
            return None
        note = "已核验，保留上次成片"
        edit = ""
        if side:
            if side.is_symlink():
                return None
            if side.exists():
                if not side.is_file() or not recipe_hash or _fingerprint(side,cancel)!=recipe_hash:
                    return None
                edit = recipe_hash
            else:
                _cancelled(cancel)
                doc = SimpleNamespace(path=item.path,source_hash=source_hash)
                if (not recipe_hash or
                        sha256(recipe.recipe_bytes(doc,item.params,item.state)).hexdigest()!=recipe_hash):
                    # A migrated recipe may serialize differently. Never attach
                    # unverified edits to a client's existing raster.
                    return None
                _verify_lut(item,lut,cancel)
                recipe.save_recipe(side,doc,item.params,item.state,overwrite=False)
                edit = _fingerprint(side,cancel)
                if edit!=recipe_hash:
                    raise ValueError("补存期间配方被更改，请核对交付目录")
                note = "成片已核验，仅补存缺失配方"
        _verify_lut(item,lut,cancel)
        self._write(token,key,slot,digest,edit,(width,height),True)
        return batch.Result(item,"verified",output=str(photo),size=(width,height),
                            sidecar=str(side) if side else "",updated=replace(item,sha256=source_hash),
                            message=note)

    def _process(self,item,operation,cancel):
        _cancelled(cancel)
        item.require_source()
        token = _identity(item.path)
        lut = lut_source.for_render(item.params,cancel=cancel)
        settings_key = _settings_key(item,self.options,lut)
        source_hash = item.sha256
        # Verify current source bytes even when its project has a fingerprint.
        # A fresh export already computes that hash in the original decoder.
        if self.resume:
            try:
                actual = _fingerprint(item.path,cancel)
                if source_hash and source_hash!=actual:
                    raise ValueError("照片内容已经变化，已停止套用旧调整，请重新关联原片")
                source_hash = actual
            except engine.RenderCancelled:
                raise
            except Exception as exc:
                exc._qingying_source_error = True
                raise
            key = _digest((source_hash,settings_key))
            proof = self._proof(token,key)
            if proof is not None:
                verified = self._verified(item,source_hash,token,key,proof,cancel,lut)
                if verified:
                    return verified

        prepared = None
        def before_publish(temp,target,size,digest):
            nonlocal prepared
            if source_hash and source_hash!=digest:
                raise ValueError("读取期间原片发生变化，请重新核对")
            key = _digest((digest,settings_key))
            slot = _slot(item,self.options,target)
            image = _fingerprint(temp,cancel)
            edit = ""
            if self.options.sidecar:
                doc = SimpleNamespace(path=item.path,source_hash=digest)
                try:
                    edit = sha256(recipe.recipe_bytes(doc,item.params,item.state)).hexdigest()
                except (OSError,ValueError):
                    # Preserve the existing batch contract: the image may
                    # succeed when an optional recipe is too large to save.
                    pass
            _cancelled(cancel)
            _verify_lut(item,lut,cancel)
            # The encoder embeds an ICC which may have a creation timestamp.
            # Record this exact byte stream before the atomic file publication.
            self._write(token,key,slot,image,edit,size,False)
            prepared = image,edit

        with lut_source.use(lut):
            result = operation(item,cancel=cancel,before_publish=before_publish)
        if result.output and result.updated and result.status=="done":
            try:
                # Never adopt different bytes supplied by an external process
                # in between publication and completing the receipt.
                never_cancel = lambda:False
                image = _fingerprint(result.output,never_cancel)
                edit = _fingerprint(result.sidecar,never_cancel) if result.sidecar else ""
                if prepared!=(image,edit):
                    raise ValueError("目标文件已被更改，请核对交付目录")
                with self.db:
                    self.db.execute("UPDATE plan SET finished=1 WHERE run=? AND source=?",
                                    (self.identifier,token))
            except (OSError,ValueError,sqlite3.Error) as exc:
                self.warning = "成片已写入，交付记录未能确认。"+str(exc)
                result.status = "warning"
                result.message = self.warning
        return result

    def run(self,operation,*,progress=None,cancel=lambda:False):
        try:
            try:
                self._begin()
            except (OSError,sqlite3.Error,ValueError) as exc:
                self.warning = "本地续导记录不可用。"+str(exc)
                if self.resume:
                    return [batch.Result(it,"failed",message=self.warning) for it in self.items]
                # Read-only preferences must never prevent a fresh delivery.
                return batch.run(self.items,lambda item,cancel:_without_receipt(item,operation,cancel),
                                 progress=progress,cancel=cancel)
            def checked(item,*,cancel):
                return self._process(item,operation,cancel)
            return batch.run(self.items,checked,progress=progress,cancel=cancel)
        finally:
            if self.db is not None:
                self.db.close()
                self.db = None
            if self.lock is not None:
                self.lock.unlock()
                self.lock = None
