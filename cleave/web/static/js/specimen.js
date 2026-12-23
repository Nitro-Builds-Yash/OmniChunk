(() => {
  const s = document.getElementById('specimen');
  const say = { omni: 'Three chunks. The table keeps its caption, its header and every row.',
                fixed: 'Three chunks. One sentence is split, and two rows no longer say what their numbers mean.' };
  s.querySelectorAll('input').forEach((i) => i.addEventListener('change', () => {
    s.dataset.cut = i.value; document.getElementById('sp-verdict').textContent = say[i.value];
  }));
})();
