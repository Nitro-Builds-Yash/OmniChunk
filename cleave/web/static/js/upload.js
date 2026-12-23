(() => {
  const input = document.getElementById('file-input');
  const zone = document.getElementById('drop-zone');
  const list = document.getElementById('file-list');
  const submit = document.getElementById('submit-btn');
  const form = document.getElementById('upload-form');
  let files = [];

  const size = (b) => b < 1024 ? b + ' B' : b < 1048576 ? (b / 1024).toFixed(0) + ' KB' : (b / 1048576).toFixed(1) + ' MB';

  function sync() {
    const dt = new DataTransfer();
    files.forEach((f) => dt.items.add(f));
    input.files = dt.files;
    list.replaceChildren();
    files.forEach((f, i) => {
      // Built from text nodes: a file name can never become markup.
      const li = document.createElement('li');
      li.className = 'flex items-center justify-between gap-3 rounded-[14px] bg-white/10 px-3 py-2 text-[14px]';
      const name = document.createElement('span');
      name.className = 'truncate';
      name.textContent = f.name;
      const meta = document.createElement('span');
      meta.className = 'flex items-center gap-3 shrink-0 paper-quiet';
      meta.textContent = size(f.size);
      const rm = document.createElement('button');
      rm.type = 'button';
      rm.className = 'btn btn-line btn-sm';
      rm.textContent = 'Remove';
      rm.setAttribute('aria-label', 'Remove ' + f.name);
      rm.addEventListener('click', () => { files.splice(i, 1); sync(); });
      meta.appendChild(rm);
      li.append(name, meta);
      list.appendChild(li);
    });
    submit.disabled = files.length === 0;
    submit.textContent = files.length ? `Chunk ${files.length} file${files.length > 1 ? 's' : ''}` : 'Choose files to start';
  }

  input.addEventListener('change', () => { files = Array.from(input.files); sync(); });
  ['dragenter', 'dragover'].forEach((ev) => zone.addEventListener(ev, (e) => {
    e.preventDefault(); zone.classList.add('is-over');
  }));
  ['dragleave', 'drop'].forEach((ev) => zone.addEventListener(ev, (e) => {
    e.preventDefault(); zone.classList.remove('is-over');
  }));
  zone.addEventListener('drop', (e) => {
    files = files.concat(Array.from(e.dataTransfer.files));
    sync();
  });
  form.addEventListener('submit', () => {
    submit.disabled = true;
    submit.textContent = 'Uploading…';
  });
})();
